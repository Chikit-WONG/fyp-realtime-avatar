"""Incremental speech clauses without an action/JSON generation dependency."""
import re

class Clauses:
    def __init__(self, minimum=8, maximum=48):
        self.pending=''; self.minimum=minimum; self.maximum=maximum

    def feed(self, delta, final=False):
        self.pending+=delta
        ready=[]
        while self.pending:
            ends=[m.end() for m in re.finditer(r'[。！？!?；;，,\n]', self.pending)
                  if m.end()>=self.minimum]
            if ends:cut=ends[0]
            elif len(self.pending)>=self.maximum:
                cut=self.pending.rfind(' ',self.minimum,self.maximum+1)
                if cut<0:cut=self.maximum
            elif final:cut=len(self.pending)
            else:break
            text=self.pending[:cut].strip();self.pending=self.pending[cut:]
            if text:ready.append(text)
        return ready
