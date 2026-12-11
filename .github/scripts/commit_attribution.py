import re
import subprocess

AI_AUTHOR_NAME_PATTERN = re.compile(
    r'\b(?:claude code|copilot|codex|cursor|gemini cli|gemini code assist|qoder|devin ai|ai assistant)\b',
    re.IGNORECASE)
AI_AUTHOR_EMAILS = {
    'noreply@anthropic.com', 'noreply@openai.com', 'cursoragent@cursor.com',
}
ATTRIBUTION_LINE = re.compile(r'^\s*(Co-authored-by|Signed-off-by):[ \t]*(.*?)[ \t]*$', re.IGNORECASE)
TRAILER_LINE = re.compile(r'^[A-Za-z][A-Za-z0-9-]*:[ \t]+\S')


def _check_not_ai(value):
    identity = re.fullmatch(r'(.*?)\s*<([^<>\s]+)>', value)
    name, email = identity.groups() if identity else (value, '')
    if AI_AUTHOR_NAME_PATTERN.search(' '.join(name.split())) or email.casefold() in AI_AUTHOR_EMAILS:
        raise ValueError('AI tool attribution is not allowed; preserve human co-authors and DCO sign-offs')


def validate_attribution(message):
    lines = message.splitlines()
    for line in lines:
        match = ATTRIBUTION_LINE.fullmatch(line)
        if match:
            _check_not_ai(match[2])
    git_trailers = subprocess.check_output(
        ['git', 'interpret-trailers', '--parse', '--no-divider'], input='Attribution check\n\n' + message,
        text=True).splitlines()
    git_attribution = []
    for line in git_trailers:
        match = ATTRIBUTION_LINE.fullmatch(line)
        if not match:
            continue
        _check_not_ai(match[2])
        git_attribution.append(f'{match[1]}: {match[2]}')
    trailing = []
    end = len(lines)
    while end > 0 and not lines[end - 1].strip():
        end -= 1
    for line in reversed(lines[:end]):
        if not line or line[0].isspace():
            break
        match = ATTRIBUTION_LINE.fullmatch(line)
        if match:
            trailing.append(f'{match[1]}: {match[2]}')
            continue
        if TRAILER_LINE.match(line):
            continue
        break
    trailing.reverse()
    return trailing or git_attribution
