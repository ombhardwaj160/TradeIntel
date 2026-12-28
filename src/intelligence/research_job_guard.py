"""Research-only Windows job cap that covers the interpreter and its descendants."""
import ctypes
from ctypes import wintypes
import sys


class BasicLimits(ctypes.Structure):
    _fields_=[('process_time',ctypes.c_longlong),('job_time',ctypes.c_longlong),
              ('flags',wintypes.DWORD),('min_ws',ctypes.c_size_t),('max_ws',ctypes.c_size_t),
              ('processes',wintypes.DWORD),('affinity',ctypes.c_size_t),('priority',wintypes.DWORD),
              ('scheduling',wintypes.DWORD)]


class ExtendedLimits(ctypes.Structure):
    _fields_=[('basic',BasicLimits),('io_counters',ctypes.c_uint64*6),
              ('process_memory_limit',ctypes.c_size_t),('job_memory_limit',ctypes.c_size_t),
              ('peak_process_memory',ctypes.c_size_t),('peak_job_memory',ctypes.c_size_t)]


class ResearchJob:
    """Attach from the actual interpreter before starting descendants. Fail closed."""
    def __init__(self,limit):
        if sys.platform!='win32' or not isinstance(limit,int) or limit<=0:
            raise ValueError('A positive Windows job memory limit is required')
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        api.CreateJobObjectW.argtypes=(ctypes.c_void_p,wintypes.LPCWSTR)
        api.CreateJobObjectW.restype=wintypes.HANDLE
        api.GetCurrentProcess.argtypes=()
        api.GetCurrentProcess.restype=wintypes.HANDLE
        api.CloseHandle.argtypes=(wintypes.HANDLE,)
        api.AssignProcessToJobObject.argtypes=(wintypes.HANDLE,wintypes.HANDLE)
        api.SetInformationJobObject.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
        api.QueryInformationJobObject.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p)
        self.api=api
        self.handle=api.CreateJobObjectW(None,None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info=ExtendedLimits()
            info.basic.flags=0x200|0x2000  # Job commit cap and kill-on-last-close.
            info.job_memory_limit=limit
            if not api.SetInformationJobObject(self.handle,9,ctypes.byref(info),ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not api.AssignProcessToJobObject(self.handle,api.GetCurrentProcess()):
                raise ctypes.WinError(ctypes.get_last_error())
        except OSError:
            api.CloseHandle(self.handle)
            raise
        # Keep the non-inheritable handle until this dedicated host exits.

    def status(self):
        info=ExtendedLimits()
        if not self.api.QueryInformationJobObject(self.handle,9,ctypes.byref(info),ctypes.sizeof(info),None):
            raise ctypes.WinError(ctypes.get_last_error())
        return {'job_commit_limit':info.job_memory_limit,'peak_job_commit_bytes':info.peak_job_memory}
