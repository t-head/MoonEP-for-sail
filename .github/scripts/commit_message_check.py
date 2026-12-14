import base64
import os
import re
import subprocess
import sys
import tempfile

from commit_attribution import validate_attribution
import review_automation as routing
from reviewer_api import GitHub

CHECK = 'MoonEP Commit Message & DCO'
ISSUE_OWNER = r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?'
ISSUE_REPO = (
    r'(?![A-Za-z0-9_.-]+\.(?:c|cc|cpp|cu|cuh|h|hh|hpp|py|md|rst|txt|sh|yml|yaml|json|toml|xml)\b)'
    r'[A-Za-z0-9_.-]+')
CROSS_REPO_ISSUE = rf'{ISSUE_OWNER}/{ISSUE_REPO}#[1-9][0-9]*\b'
BARE_ISSUE = r'#[1-9][0-9]*\b'
ISSUE_TARGET = rf'(?:{CROSS_REPO_ISSUE}|{BARE_ISSUE})'
ISSUE_URL = rf'https://github\.com/{ISSUE_OWNER}/[A-Za-z0-9_.-]+/issues/[1-9][0-9]*\b'
ISSUE_REFERENCE = re.compile(
    rf'(?i:\b(?:Refs|Closes|Fixes)):?[ \t]+(?:{ISSUE_TARGET}|{ISSUE_URL})'
    rf'(?:(?:[ \t]*[,;][ \t]*(?:(?i:and)[ \t]+)?|[ \t]+(?i:and)[ \t]+|[ \t]*&[ \t]*|[ \t]+)'
    rf'(?:{ISSUE_TARGET}|{ISSUE_URL}))*|{ISSUE_URL}')
NON_ISSUE_PREFIX = re.compile(
    r'(?i:\b(?:channel|rank|port|slot|gpu|ppu|nic|qp|cq|step|stage|phase|attempt|retry|'
    r'line|case|item|node|host|device|thread|warp|block|lane|stream|buffer|group|bucket|index)[ \t]+)$')
ISSUE_IDENTIFIER = re.compile(
    rf'{ISSUE_URL}|(?<![A-Za-z0-9_/#]){CROSS_REPO_ISSUE}|(?<![A-Za-z0-9_/#]){BARE_ISSUE}')


def _iter_issue_identifiers(body, clauses=None):
    if clauses is None:
        clauses = list(ISSUE_REFERENCE.finditer(body))
    for match in ISSUE_IDENTIFIER.finditer(body):
        in_clause = any(clause.start() <= match.start() < clause.end() for clause in clauses)
        if match[0].startswith('#') and not in_clause:
            line_start = body.rfind('\n', 0, match.start()) + 1
            if NON_ISSUE_PREFIX.search(body[line_start:match.start()]):
                continue
        yield match


def reference_clauses(message):
    body = '\n'.join(message.splitlines()[1:])
    clauses = list(ISSUE_REFERENCE.finditer(body))
    unmarked = [match for match in _iter_issue_identifiers(body, clauses)
                if not any(clause.start() <= match.start() < clause.end() for clause in clauses)]
    return [match[0] for match in sorted(clauses + unmarked, key=lambda match: match.start())]


def reference_targets(message):
    body = '\n'.join(message.splitlines()[1:])
    return list(dict.fromkeys(match[0] for match in _iter_issue_identifiers(body)))


def read_commits(api, pr):
    commits = api.pages(f"/pulls/{pr['number']}/commits")
    if (not commits or len(commits) != pr['commits'] or pr['commits'] > 250
            or commits[-1]['sha'] != pr['head']['sha']):
        raise ValueError('Incomplete or changed PR commit list')
    return commits


def read_git_commits(directory, base_sha, head_sha):
    if any(not re.fullmatch(r'[0-9a-f]{40}', sha) for sha in (base_sha, head_sha)):
        raise ValueError('Invalid PR Git revision')
    output = subprocess.check_output(
        ['git', '-C', str(directory), 'log', '--reverse', '--no-merges', '-z',
         '--format=%H%x00%an%x00%ae%x00%B', f'{base_sha}..{head_sha}'],
        text=True, timeout=60)
    fields = output.split('\0')
    if fields[-1] == '':
        fields.pop()
    if len(fields) % 4 or any(not re.fullmatch(r'[0-9a-f]{40}', fields[index])
                             for index in range(0, len(fields), 4)):
        raise ValueError('Invalid contribution commit records')
    return [{'sha': fields[index], 'commit': {'author': {'name': fields[index + 1], 'email': fields[index + 2]},
                                            'message': fields[index + 3]}}
            for index in range(0, len(fields), 4)]


def read_contribution_commits(api, pr):
    base_sha, head_sha = pr['base']['sha'], pr['head']['sha']
    if (type(pr['number']) is not int or pr['number'] <= 0
            or any(not re.fullmatch(r'[0-9a-f]{40}', sha) for sha in (base_sha, head_sha))):
        raise ValueError('Invalid PR Git revision')
    credentials = base64.b64encode(f'x-access-token:{api.token}'.encode()).decode()
    environment = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_CONFIG_NOSYSTEM': '1',
                   'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_COUNT': '1',
                   'GIT_CONFIG_KEY_0': 'http.https://github.com/.extraheader',
                   'GIT_CONFIG_VALUE_0': 'AUTHORIZATION: basic ' + credentials}
    with tempfile.TemporaryDirectory(prefix='moonep-commit-check-') as directory:
        try:
            subprocess.run(['git', 'init', '--bare', '--quiet', directory], check=True,
                           capture_output=True, text=True, timeout=30, env=environment)
            subprocess.run(
                ['git', '-C', directory, 'fetch', '--quiet', '--no-tags', '--filter=blob:none',
                 f'https://github.com/{api.repository}.git', f'{base_sha}:refs/review/base',
                 f"refs/pull/{pr['number']}/head:refs/review/head"],
                check=True, capture_output=True, text=True, timeout=300, env=environment)
            fetched = subprocess.check_output(
                ['git', '-C', directory, 'rev-parse', 'refs/review/head'],
                text=True, timeout=30, env=environment).strip()
            if fetched != head_sha:
                raise ValueError('PR changed before Git commit checks; rerun the workflow')
            return read_git_commits(directory, base_sha, head_sha)
        except subprocess.CalledProcessError:
            raise ValueError('Could not read contribution commits from Git; rerun the workflow') from None


def validate_commit(commit):
    message = commit['commit']['message']
    author = commit['commit']['author']
    lines = message.splitlines()
    errors, notices = [], []
    if not lines or not lines[0].strip():
        errors.append('title must not be empty')
    elif len(lines[0]) > 50:
        notices.append('title exceeds the recommended 50 characters')
    if len(lines) > 1 and lines[1] != '':
        errors.append('second line must be blank')
    if not ISSUE_REFERENCE.search('\n'.join(lines[1:])):
        errors.append('missing issue reference in commit body')
    try:
        trailers = validate_attribution(message)
    except ValueError as error:
        errors.append(str(error))
        trailers = []
    signoffs = [match.groups() for line in trailers if (match := re.fullmatch(
        r'Signed-off-by: (\S(?:.*\S)?) <([^<>\s]+@[^<>\s]+)>', line))]
    if not signoffs:
        errors.append('missing valid Signed-off-by trailer')
    elif (author['name'], author['email']) not in signoffs:
        errors.append('Signed-off-by name and email must match the commit author')
    return errors, notices


def publish_status(api, sha, state, description):
    api.request('POST', f'/statuses/{sha}', {
        'context': CHECK, 'state': state, 'description': description,
        'target_url': f"https://github.com/{api.repository}/actions/runs/{os.environ['GITHUB_RUN_ID']}"})


def check_pr(api, pr):
    publish_status(api, pr['head']['sha'], 'pending', 'Checking contribution commits and DCO')
    try:
        commits = read_contribution_commits(api, pr)
        failures = []
        for commit in commits:
            errors, notices = validate_commit(commit)
            for notice in notices:
                print(f"::notice::{commit['sha'][:12]}: {notice}")
            failures.extend(f"{commit['sha'][:12]}: {error}" for error in errors)
        if routing.snapshot(api.request('GET', f"/pulls/{pr['number']}")) != routing.snapshot(pr):
            raise ValueError('PR changed during commit checks; rerun the workflow')
        for failure in failures:
            print(failure)
        publish_status(api, pr['head']['sha'], 'failure' if failures else 'success',
                       'Commit message or DCO validation failed; see Details' if failures
                       else 'All contribution commits satisfy message and DCO rules')
        print(f'Checked {len(commits)} contribution commits for message format and DCO.')
        return not failures
    except Exception:
        publish_status(api, pr['head']['sha'], 'error', 'Could not verify contribution commits; see Details')
        raise


def main():
    api = GitHub(os.environ['GITHUB_REPOSITORY'], os.environ['GITHUB_TOKEN'])
    number = int(os.environ['PR_NUMBER'])
    if number <= 0:
        raise ValueError('Invalid PR number')
    pr = api.request('GET', f'/pulls/{number}')
    if (pr['state'] != 'open' or pr['base']['repo']['full_name'] != api.repository
            or (pr['base']['ref'] != 'master' and not pr['base']['ref'].startswith('ppu-release-'))):
        return
    if not check_pr(api, pr):
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
