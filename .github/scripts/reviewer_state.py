import base64
import json
import re

from reviewer_api import GitHubError, valid_user_id

STATE_BRANCH = "workflow/review"


def read_state_file(api, revision, path, optional=False):
    try:
        file = api.request("GET", f"/contents/{path}?ref={revision}")
    except GitHubError as error:
        if optional and error.status == 404:
            return None
        raise
    if file.get("encoding") == "none":
        file = api.request("GET", f"/git/blobs/{file['sha']}")
    if file.get("encoding") != "base64":
        raise ValueError(f"Cannot read review state: {path}")
    record = json.loads(base64.b64decode("".join(file["content"].split()), validate=True))
    if not isinstance(record, dict):
        raise ValueError("Invalid review state")
    return record


def validate_reviewers(reviewers):
    if not isinstance(reviewers, dict) or any(
            not isinstance(module, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", module)
            or not valid_user_id(user_id) for module, user_id in reviewers.items()):
        raise ValueError("Invalid saved Reviewer IDs")


def empty_assignment():
    return {"reviewers": {}, "classification": None}


def validate_assignment(record):
    if record is None:
        return empty_assignment()
    if (not {"reviewers", "classification"} <= set(record) <= {"reviewers", "classification", "pending_run_id"}
            or not isinstance(record["classification"], dict)
            or ("pending_run_id" in record
                and (type(record["pending_run_id"]) is not int or record["pending_run_id"] <= 0))):
        raise ValueError("Invalid saved PR assignment")
    validate_reviewers(record["reviewers"])
    return record


def read_pr_assignment(api, number):
    return validate_assignment(read_state_file(api, STATE_BRANCH, f"assignments/{number}.json", optional=True))


def read_assignments(api, number):
    try:
        revision = api.request("GET", f"/git/ref/heads/{STATE_BRANCH}")["object"]["sha"]
    except GitHubError as error:
        if error.status == 404:
            return empty_assignment(), {}, None
        raise
    rotation = read_state_file(api, revision, "rotation.json")
    validate_reviewers(rotation)
    record = validate_assignment(read_state_file(api, revision, f"assignments/{number}.json", optional=True))
    return record, rotation, revision


def save_assignment(api, number, previous, record, rotation, revision):
    validate_assignment(record)
    if record == previous:
        return revision
    new_choices = {module: user_id for module, user_id in record["reviewers"].items()
                   if previous["reviewers"].get(module) != user_id}
    files = {f"assignments/{number}.json": record}
    if new_choices or not revision:
        files["rotation.json"] = {**rotation, **new_choices}
    tree = {"tree": [{"path": path, "mode": "100644", "type": "blob",
                      "content": json.dumps(data, indent=2, sort_keys=True) + "\n"}
                     for path, data in files.items()]}
    if revision:
        tree["base_tree"] = api.request("GET", f"/git/commits/{revision}")["tree"]["sha"]
    tree_sha = api.request("POST", "/git/trees", tree)["sha"]
    commit = api.request("POST", "/git/commits", {
        "message": f"review: update PR #{number}", "tree": tree_sha,
        "parents": [revision] if revision else []})["sha"]
    if revision:
        api.request("PATCH", f"/git/refs/heads/{STATE_BRANCH}", {"sha": commit, "force": False})
    else:
        api.request("POST", "/git/refs", {"ref": f"refs/heads/{STATE_BRANCH}", "sha": commit})
    return commit
