"""CPU-only regression in the exact recording Chromium container."""
import contextlib
import http.server
import json
import socket
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import browser_ports as bp

def run(directory):
    from playwright.sync_api import sync_playwright, Error
    import browser as recorder
    directory.mkdir(parents=True)
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).parent),pattern="test_browser_ports.py")
    result=unittest.TextTestRunner(stream=sys.stderr,verbosity=2).run(suite)
    assert result.wasSuccessful()
    observations=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=["--disable-gpu","--disable-dev-shm-usage"])
        version=browser.version
        try:
            page=browser.new_page()
            try:
                page.goto("http://127.0.0.1:6665/",timeout=10000)
            except Error as exc:
                assert "ERR_UNSAFE_PORT" in str(exc),str(exc)
            else:
                raise AssertionError("Expected unchanged Chromium restriction on6665")
            page.close()
            for i in range(20):
                folder=directory/("page-%02d"%i);folder.mkdir()
                choose=iter([6665,10080,bp.candidate_port()])
                original=bp.candidate_port
                def forced():
                    return next(choose,None) or original()
                with patch.object(bp,"candidate_port",side_effect=forced):
                    server=recorder.serve(folder,dict(calibration=True,job_id=None,gateway_ws="ws://127.0.0.1:20000/ws"))
                page=browser.new_page()
                try:
                    response=page.goto(server.origin,timeout=10000)
                    assert response.status==200 and page.locator("#connect").is_visible()
                    observations.append(dict(port=server.server_port,page_loaded=True))
                finally:
                    page.close();server.shutdown();server.server_close()
        finally:browser.close()
    proof=dict(passed=True,gpu_used=False,cpu_unit_tests=result.testsRun,blocked_6665_confirmed=True,
               browser_security_unchanged=True,browser_version=version,page_navigations=len(observations),observations=observations)
    (directory/"port-check-result.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(json.dumps(proof))
    return proof
