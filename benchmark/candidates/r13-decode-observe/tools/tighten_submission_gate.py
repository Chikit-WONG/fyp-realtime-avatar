from pathlib import Path
import ast
H=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project/deployment/r13-decode-observe-20261109-r1')
f=H/'operator.py';s=f.read_text();n=" assert semantic.get('qualifies_for_GPU') is True, 'Finite action duration must be qualified before GPU submission'"
assert s.count(n)==1
s=s.replace(n,n+"\n assert semantic['host_phase_instrumentation_only'] and semantic['baseline_AV_thirteen_files_exact_806963']\n assert all(x['decode_diagnostic_CPU_tests']==9 and x['worker_cpu_passed']==415 and x['gateway_passed']==162 for x in semantic['cpu'].values())\n assert semantic['controller_tests']==15")
ast.parse(s);f.write_text(s,encoding='utf-8')
f=H/'finalize_cpu_qualification.py';s=f.read_text();n="browser=read(H/'preflight-browser.json');assert browser['exit']==0"
assert s.count(n)==1
s=s.replace(n,"window=read(H/'preflight-window.json');assert window['exit']==0 and 'Ran 15 tests' in window['stderr']\n"+n)
ast.parse(s);f.write_text(s,encoding='utf-8')
print('New diagnostic submission gate strengthened before qualification finalization; frozen payload/revisions unchanged.')
