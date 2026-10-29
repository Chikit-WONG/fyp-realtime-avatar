"""Only same-job, successful real inference can satisfy candidate readiness."""
import json
from pathlib import Path


def warmup_state(root, job_id, required=True, gateway_instance=None):
    if not required:
        return {"ready": True, "state": "disabled_for_control"}
    try:
        report = json.loads((Path(root) / "results" / ("warmup-ready-" + str(job_id) + ".json")).read_text())
        passed = (str(report.get("job_id")) == str(job_id)
                  and report.get("success") is True
                  and report.get("completed_stages") == ["text", "audio"]
                  and (gateway_instance is None or report.get('gateway_instance') == gateway_instance))
        if passed:
            return {"ready": True, "state": "inference_verified", "completed_utc": report.get("completed_utc")}
    except (OSError, ValueError, TypeError):
        pass
    return {"ready": False, "state": "awaiting_real_inference"}


def components_ready(responses):
    """HTTP 200 alone is insufficient when a service supplies ready:false."""
    for response in responses:
        if isinstance(response, BaseException) or getattr(response, "status_code", None) != 200:
            return False
        try:
            payload = response.json()
        except ValueError:
            continue  # sglang health may intentionally return an empty body.
        if isinstance(payload, dict) and payload.get("ready") is False:
            return False
    return True
