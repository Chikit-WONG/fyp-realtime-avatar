"""Own ephemeral service sockets until each child starts; never stop other users."""
import secrets,socket,importlib.util
from pathlib import Path
_sp=importlib.util.spec_from_file_location("owned_browser_ports",Path(__file__).with_name("browser_ports.py"))
_bp=importlib.util.module_from_spec(_sp);_sp.loader.exec_module(_bp)
ROLES=('engine','liveact','llm','voxcpm-tts','voxcpm-omni','turn')
class PortLease:
 def __init__(self):
  self.held={};self.ports={};self.relay=[]
  try:
   for role in ROLES:
    for attempt in range(64):
     sockets=[]
     try:
      tcp=socket.socket();sockets.append(tcp)
      tcp.bind(('0.0.0.0',_bp.candidate_port() if role=='engine' else 0));port=tcp.getsockname()[1]
      if role=='engine':assert _bp.browser_port(port),'browser port policy'
      if role=='turn':
       udp=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sockets.append(udp);udp.bind(('0.0.0.0',port))
      self.held[role]=sockets;self.ports[role]=port;break
     except OSError:
      for s in sockets:s.close()
    else:raise RuntimeError('Cannot reserve owned service port: '+role)
   for attempt in range(128):
    low=32000+secrets.randbelow(900)*32;sockets=[]
    try:
     for port in range(low,low+20):
      s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sockets.append(s);s.bind(('0.0.0.0',port))
     self.relay=sockets;self.relay_min=low;self.relay_max=low+19;break
    except OSError:
     for s in sockets:s.close()
   else:raise RuntimeError('Cannot reserve owned TURN relay range')
  except BaseException:self.close();raise
 def release(self,role):
  for s in self.held.pop(role,[]):s.close()
  if role=='turn':
   for s in self.relay:s.close()
   self.relay=[]
 def close(self):
  for role in list(self.held):self.release(role)
  for s in self.relay:s.close()
  self.relay=[]
 def public(self):
  return {'ports':dict(self.ports),'relay_min':self.relay_min,'relay_max':self.relay_max,'local_browser_ports':{'engine':18580,'turn':18578},'socket_reservations_held_until_child_launch':True}

def selfcheck():
 def blocked(port,kind):
  s=socket.socket(socket.AF_INET,kind)
  try:s.bind(('0.0.0.0',port));return False
  except OSError:return True
  finally:s.close()
 a=PortLease();b=PortLease()
 try:
  assert len(set(a.ports.values())|set(b.ports.values()))==12
  for lease in [a,b]:
   assert all(blocked(p,socket.SOCK_STREAM) for p in lease.ports.values())
   assert blocked(lease.ports['turn'],socket.SOCK_DGRAM)
   assert all(blocked(p,socket.SOCK_DGRAM) for p in range(lease.relay_min,lease.relay_max+1))
  port=a.ports['engine'];a.release('engine');assert not blocked(port,socket.SOCK_STREAM)
  return {'passed':True,'two_simultaneous_isolated_allocations':True,'tcp_and_turn_udp_reservations_verified':True,'individual_release_verified':True,'gpu_used':False}
 finally:a.close();b.close()
if __name__=='__main__':
 import json
 print(json.dumps(selfcheck()))
