"""Only normal own-user, own-group and Slurm-service name resolution; no account enumeration."""
import grp,os,pwd
EXPECTED={'user':'ckwong627','uid':13355,'group':'formal','gid':10034,'slurm':'slurm','slurm_uid':941}
def need(value,message):
 if not value:raise ValueError(message)
def collect():
 result={'uid':os.getuid(),'euid':os.geteuid(),'gid':os.getgid(),'egid':os.getegid(),'errors':[]}
 calls=[('own_uid',lambda:pwd.getpwuid(result['uid']),('pw_name','pw_uid','pw_gid')),
  ('own_name',lambda:pwd.getpwnam(EXPECTED['user']),('pw_name','pw_uid','pw_gid')),
  ('group_gid',lambda:grp.getgrgid(result['gid']),('gr_name','gr_gid')),
  ('group_name',lambda:grp.getgrnam(EXPECTED['group']),('gr_name','gr_gid')),
  ('slurm_name',lambda:pwd.getpwnam(EXPECTED['slurm']),('pw_name','pw_uid'))]
 for key,call,fields in calls:
  try:value=call();result[key]={n:getattr(value,n) for n in fields}
  except (KeyError,OSError) as exc:result[key]=None;result['errors'].append({'lookup':key,'type':type(exc).__name__,'message':str(exc)})
 return result
def validate(value):
 need(set(value)=={'uid','euid','gid','egid','errors','own_uid','own_name','group_gid','group_name','slurm_name'},'NSS observation schema')
 need(value['errors']==[],'normal NSS lookup failed')
 for key in ('uid','euid','gid','egid'):
  expected=EXPECTED['uid'] if key in ('uid','euid') else EXPECTED['gid']
  need(type(value[key]) is int and value[key]==expected,'NSS process identity mismatch '+key)
 own={'pw_name':EXPECTED['user'],'pw_uid':EXPECTED['uid'],'pw_gid':EXPECTED['gid']}
 group={'gr_name':EXPECTED['group'],'gr_gid':EXPECTED['gid']}
 for key in ('own_uid','own_name'):need(value[key]==own and type(value[key]['pw_uid']) is int and type(value[key]['pw_gid']) is int,'normal NSS own-user mapping mismatch '+key)
 for key in ('group_gid','group_name'):need(value[key]==group and type(value[key]['gr_gid']) is int,'normal NSS group mapping mismatch '+key)
 need(value['slurm_name']=={'pw_name':EXPECTED['slurm'],'pw_uid':EXPECTED['slurm_uid']} and type(value['slurm_name']['pw_uid']) is int,'normal NSS Slurm-service mapping mismatch')
 return value
def validate_scheduler_fields(fields):
 need(fields.get('UserId')==EXPECTED['user']+'('+str(EXPECTED['uid'])+')','scheduler username/UID mismatch')
 need(fields.get('GroupId')==EXPECTED['group']+'('+str(EXPECTED['gid'])+')','scheduler group/GID mismatch')
 return fields
