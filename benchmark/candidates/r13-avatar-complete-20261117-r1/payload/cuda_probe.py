"""CUDA driver enumeration only, under unchanged Slurm mask; creates no context."""
import ctypes,json,os,uuid
expected=int(os.environ.get('DH_EXPECTED_DEVICE_COUNT','2'));assert expected in (1,2,3)
assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==expected
lib=ctypes.CDLL('libcuda.so.1')
class ID(ctypes.Structure):_fields_=[('data',ctypes.c_ubyte*16)]
def call(name,*args):
 code=getattr(lib,name)(*args)
 if code:raise RuntimeError((name,code))
call('cuInit',0);n=ctypes.c_int();call('cuDeviceGetCount',ctypes.byref(n));assert n.value==expected
rows=[]
for i in range(n.value):
 device=ctypes.c_int();call('cuDeviceGet',ctypes.byref(device),i)
 ident=ID();call('cuDeviceGetUuid_v2',ctypes.byref(ident),device)
 name=ctypes.create_string_buffer(256);pci=ctypes.create_string_buffer(64);total=ctypes.c_size_t();major=ctypes.c_int();minor=ctypes.c_int()
 call('cuDeviceGetName',name,len(name),device);call('cuDeviceGetPCIBusId',pci,len(pci),device);call('cuDeviceTotalMem_v2',ctypes.byref(total),device)
 call('cuDeviceGetAttribute',ctypes.byref(major),75,device);call('cuDeviceGetAttribute',ctypes.byref(minor),76,device)
 rows.append({'ordinal':i,'uuid':'GPU-'+str(uuid.UUID(bytes=bytes(ident.data))),'name':name.value.decode(),'pci':pci.value.decode(),'total_bytes':total.value,'compute_capability':[major.value,minor.value]})
print(json.dumps(rows))
