"""Run-time compilation and launch of CUDA C kernels: NVRTC and the CUDA driver, through ``ctypes``.

No compiler toolchain is needed: NVRTC ships with the CUDA wheels torch is installed with. A compiled
image is cached in-process by the hash of its source and options. Kernels are launched on torch's
current stream, so a launch is ordered with torch's own work and can be captured in a CUDA graph; a
launch reads no device memory on the host and never synchronises.

Compilation uses NVRTC's IEEE defaults, stated explicitly: no fast-math, no flush-to-zero, correctly
rounded division and square root. Multiply-add contraction stays on, as in torch's own kernels."""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import stat
import tempfile
import threading
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch

#: The precision options every kernel is compiled with (NVRTC's defaults, spelled out).
PRECISION_OPTIONS: Tuple[str, ...] = ("--fmad=true", "--ftz=false", "--prec-div=true",
                                      "--prec-sqrt=true")

_c = ctypes
_lock = threading.Lock()
_libs: Optional[Tuple[ctypes.CDLL, ctypes.CDLL]] = None
_load_error: Optional[str] = None
_images: Dict[str, bytes] = {}
_refused: set = set()  # kernel cache folders already warned about


def _nvrtc_names() -> List[str]:
    """Library names to try, the one of torch's CUDA major version first."""
    major = str(torch.version.cuda or "").split(".")[0]
    names = [f"libnvrtc.so.{v}" for v in ("12", "13")]
    if major in ("12", "13"):
        names.sort(key=lambda n: not n.endswith("." + major))
    return names + ["libnvrtc.so"]


def _load_nvrtc() -> ctypes.CDLL:
    names = _nvrtc_names()
    for name in names:
        try:
            return _c.CDLL(name)
        except OSError:
            pass
    try:
        import nvidia  # the CUDA wheels torch depends on
        roots = list(nvidia.__path__)
    except ImportError:
        roots = []
    for root in roots:
        # cuda_nvrtc/lib (CUDA 12 wheels) or cu13/lib (CUDA 13 wheels)
        for pattern in (os.path.join(root, "cuda_nvrtc", "lib", "libnvrtc.so*"),
                        os.path.join(root, "cu*", "lib", "libnvrtc.so*")):
            for path in sorted(glob.glob(pattern)):
                if "builtins" in os.path.basename(path):
                    continue
                try:
                    return _c.CDLL(path)
                except OSError:
                    pass
    raise OSError(f"no NVRTC library found (tried {', '.join(names)} and the nvidia wheels)")


def _setup(nvrtc: ctypes.CDLL, cuda: ctypes.CDLL) -> None:
    vp, sz, i32 = _c.c_void_p, _c.c_size_t, _c.c_int
    nvrtc.nvrtcCreateProgram.argtypes = [_c.POINTER(vp), _c.c_char_p, _c.c_char_p, i32, vp, vp]
    nvrtc.nvrtcCompileProgram.argtypes = [vp, i32, _c.POINTER(_c.c_char_p)]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [vp, _c.POINTER(sz)]
    nvrtc.nvrtcGetProgramLog.argtypes = [vp, _c.c_char_p]
    nvrtc.nvrtcGetCUBINSize.argtypes = [vp, _c.POINTER(sz)]
    nvrtc.nvrtcGetCUBIN.argtypes = [vp, _c.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [vp, _c.POINTER(sz)]
    nvrtc.nvrtcGetPTX.argtypes = [vp, _c.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [_c.POINTER(vp)]
    nvrtc.nvrtcVersion.argtypes = [_c.POINTER(i32), _c.POINTER(i32)]
    nvrtc.nvrtcGetNumSupportedArchs.argtypes = [_c.POINTER(i32)]
    nvrtc.nvrtcGetSupportedArchs.argtypes = [_c.POINTER(i32)]
    cuda.cuModuleLoadData.argtypes = [_c.POINTER(vp), _c.c_char_p]
    cuda.cuModuleUnload.argtypes = [vp]
    cuda.cuModuleGetFunction.argtypes = [_c.POINTER(vp), vp, _c.c_char_p]
    cuda.cuModuleGetGlobal_v2.argtypes = [_c.POINTER(_c.c_uint64), _c.POINTER(sz), vp, _c.c_char_p]
    cuda.cuFuncGetAttribute.argtypes = [_c.POINTER(i32), i32, vp]
    cuda.cuLaunchKernel.argtypes = [vp, _c.c_uint, _c.c_uint, _c.c_uint, _c.c_uint, _c.c_uint,
                                    _c.c_uint, _c.c_uint, vp, _c.POINTER(vp), vp]
    cuda.cuMemcpyDtoDAsync_v2.argtypes = [_c.c_uint64, _c.c_uint64, sz, vp]
    cuda.cuCtxGetCurrent.argtypes = [_c.POINTER(vp)]
    cuda.cuCtxPushCurrent_v2.argtypes = [vp]
    cuda.cuCtxPopCurrent_v2.argtypes = [_c.POINTER(vp)]
    cuda.cuGetErrorString.argtypes = [i32, _c.POINTER(_c.c_char_p)]


_uselocale = None


class _KeepThreadLocale:
    """Restores the calling thread's C locale on exit. A call into NVRTC or the driver was seen to
    leave the thread switched to the "C" locale (``uselocale``), which makes Python's default text
    encoding (``locale.getencoding()``) ASCII for the rest of the process."""

    def __enter__(self):
        global _uselocale
        if _uselocale is None:
            try:
                fn = _c.CDLL(None).uselocale
                fn.restype, fn.argtypes = _c.c_void_p, [_c.c_void_p]
                _uselocale = fn
            except (OSError, AttributeError):
                _uselocale = False
        self.saved = _uselocale(None) if _uselocale else None
        return self

    def __exit__(self, *exc):
        if _uselocale and self.saved is not None:
            _uselocale(self.saved)
        return False


def libraries() -> Tuple[ctypes.CDLL, ctypes.CDLL]:
    """``(nvrtc, cuda)``; :class:`OSError` when either cannot be loaded."""
    global _libs, _load_error
    with _lock:
        if _libs is None and _load_error is None:
            try:
                with _KeepThreadLocale():
                    nvrtc, cuda = _load_nvrtc(), _c.CDLL("libcuda.so.1")
                    _setup(nvrtc, cuda)
                _libs = (nvrtc, cuda)
            except (OSError, AttributeError) as err:
                _load_error = str(err)
        if _libs is None:
            raise OSError(_load_error)
        return _libs


def available() -> bool:
    """CUDA is usable by torch and NVRTC and the driver library load."""
    return unavailable_reason() is None


def unavailable_reason() -> Optional[str]:
    """Why kernels cannot be compiled and run here (``None`` when they can)."""
    if not torch.cuda.is_available():
        return "torch sees no CUDA device"
    try:
        libraries()
    except OSError as err:
        return str(err)
    return None


def _check(err: int, what: str) -> None:
    if err:
        _, cuda = libraries()
        msg = _c.c_char_p()
        cuda.cuGetErrorString(int(err), _c.byref(msg))
        text = msg.value.decode() if msg.value else "unknown"
        raise RuntimeError(f"{what}: CUDA driver error {err} ({text})")


def nvrtc_version() -> Tuple[int, int]:
    nvrtc, _ = libraries()
    major, minor = _c.c_int(), _c.c_int()
    nvrtc.nvrtcVersion(_c.byref(major), _c.byref(minor))
    return int(major.value), int(minor.value)


def _supported_archs() -> List[int]:
    nvrtc, _ = libraries()
    n = _c.c_int()
    if nvrtc.nvrtcGetNumSupportedArchs(_c.byref(n)):
        return []
    arr = (_c.c_int * n.value)()
    nvrtc.nvrtcGetSupportedArchs(arr)
    return sorted(int(a) for a in arr)


def _target(device: torch.device) -> Tuple[str, bool]:
    """``("sm_XY", True)`` (a binary for this GPU) or ``("compute_XY", False)`` (PTX the driver compiles
    when NVRTC is older than the GPU)."""
    major, minor = torch.cuda.get_device_capability(device)
    cc = 10 * major + minor
    archs = _supported_archs()
    if not archs or cc in archs:
        return f"sm_{cc}", True
    below = [a for a in archs if a <= cc]
    if not below:
        raise RuntimeError(f"NVRTC {nvrtc_version()} supports no architecture <= sm_{cc}")
    return f"compute_{below[-1]}", False


def cache_dir() -> Optional[str]:
    """Where compiled images are kept between processes (:func:`aipf.paths.kernel_cache`), or ``None``:
    in memory. An image found there is loaded and run as is, so the folder must be private to the user:
    one that is owned by another user, or that its group or others can write, is refused with a
    warning (``None``, as with no cache). A folder not there yet is made with mode 0700 on first write.
    Each image file is written with mode 0600 and read only when it is this user's and its group and others
    cannot write it; it carries its length and SHA-256, so a file cut short (by a crash, say) is removed and
    compiled again."""
    from aipf.paths import kernel_cache
    found = kernel_cache()
    if found is None:
        return None
    root = str(found)
    reason = _unsafe(root)
    if reason is not None:
        _refuse(root, reason)
        return None
    return root


def _unsafe(root: str) -> Optional[str]:
    """Why the folder ``root`` may not hold images that are loaded and run, or ``None`` when it may (it
    is this user's and only this user can write it, or it does not exist yet)."""
    try:
        st = os.stat(root)
    except FileNotFoundError:
        return None
    except OSError as err:
        return f"cannot be checked ({err})"
    if not stat.S_ISDIR(st.st_mode):
        return "is not a folder"
    getuid = getattr(os, "getuid", None)
    if getuid is not None and st.st_uid != getuid():
        return f"is owned by user id {st.st_uid}, not by this user ({getuid()})"
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return f"is writable by its group or by others (mode {stat.S_IMODE(st.st_mode):o})"
    return None


def _refuse(root: str, reason: str) -> None:
    with _lock:
        first = root not in _refused
        _refused.add(root)
    if first:
        warnings.warn(f"kernel cache {root} {reason}: what it holds would be loaded and run, so it is not "
                      f"used and each process compiles its own; give it to this user with mode 0700 "
                      f"(chmod 700) to use it", RuntimeWarning, stacklevel=3)


#: How an image file of the kernel cache starts: this tag, the image's length (8 bytes, little endian) and
#: its SHA-256. A file that does not match (empty, cut short by a crash, or changed) is not loaded.
_IMAGE_TAG = b"aipf-nvrtc-image-1\0"


def _framed(image: bytes) -> bytes:
    return _IMAGE_TAG + len(image).to_bytes(8, "little") + hashlib.sha256(image).digest() + image


def _unframed(data: bytes) -> Optional[bytes]:
    """The image a cache file holds, or ``None`` when its header, length or SHA-256 does not match."""
    head = len(_IMAGE_TAG) + 8 + 32
    if len(data) < head or not data.startswith(_IMAGE_TAG):
        return None
    n = int.from_bytes(data[len(_IMAGE_TAG):len(_IMAGE_TAG) + 8], "little")
    image = data[head:]
    if n == 0 or len(image) != n or hashlib.sha256(image).digest() != data[head - 32:head]:
        return None
    return image


def _file_unsafe(st: os.stat_result) -> Optional[str]:
    """Why an image file may not be loaded and run, or ``None``: it must be a regular file of this user that
    its group and others cannot write."""
    if not stat.S_ISREG(st.st_mode):
        return "is not a regular file"
    getuid = getattr(os, "getuid", None)
    if getuid is not None and st.st_uid != getuid():
        return f"is owned by user id {st.st_uid}, not by this user ({getuid()})"
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return f"is writable by its group or by others (mode {stat.S_IMODE(st.st_mode):o})"
    return None


def _disk_read(key: str) -> Optional[bytes]:
    """The cached image of ``key``, or ``None`` (then compiled again and written anew): no file, a file that
    is not this user's or that its group or others can write (checked on the open file), or one whose header
    does not match its content (removed)."""
    root = cache_dir()
    if root is None:
        return None
    path = os.path.join(root, key + ".bin")
    try:
        with open(path, "rb") as fh:
            if _file_unsafe(os.fstat(fh.fileno())) is not None:
                return None
            data = fh.read()
    except OSError:
        return None
    image = _unframed(data)
    if image is None:
        try:
            os.remove(path)
        except OSError:
            pass
    return image


def _disk_write(key: str, image: bytes) -> None:
    root = cache_dir()
    if root is None:
        return
    tmp = None
    try:
        os.makedirs(root, mode=0o700, exist_ok=True)
        reason = _unsafe(root)  # made by someone else between the check and here
        if reason is not None:
            _refuse(root, reason)
            return
        # a new file of mode 0600 with a name of its own (threads and processes building the same image
        # each write their own), flushed to the disk before it is renamed into place
        fd, tmp = tempfile.mkstemp(prefix=f"{key}.", suffix=".tmp", dir=root)
        with os.fdopen(fd, "wb") as fh:
            fh.write(_framed(image))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, os.path.join(root, key + ".bin"))  # atomic: readers see all or nothing
        tmp = None
    except OSError:
        pass
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass


def compile_image(source: str, device: torch.device, options: Sequence[str] = ()) -> bytes:
    """A loadable image (CUBIN, or PTX for a GPU newer than NVRTC) of ``source``; cached in-process
    and on disk (:func:`cache_dir`), keyed by the source, the options, the target and NVRTC's version."""
    with _KeepThreadLocale():
        return _compile_image(source, device, options)


def _compile_image(source: str, device: torch.device, options: Sequence[str]) -> bytes:
    target, binary = _target(device)
    opts = [f"--gpu-architecture={target}", *PRECISION_OPTIONS, *options]
    key = hashlib.sha256("\0".join([source, *opts, str(nvrtc_version())]).encode()).hexdigest()
    with _lock:
        image = _images.get(key)
    if image is not None:
        return image
    image = _disk_read(key)
    if image is not None:
        with _lock:
            _images[key] = image
        return image
    nvrtc, _ = libraries()
    prog = _c.c_void_p()
    err = nvrtc.nvrtcCreateProgram(_c.byref(prog), source.encode(), b"cell_kernels.cu", 0, None,
                                   None)
    if err:
        raise RuntimeError(f"nvrtcCreateProgram failed ({err})")
    try:
        arr = (_c.c_char_p * len(opts))(*[o.encode() for o in opts])
        err = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        size = _c.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, _c.byref(size))
        log = _c.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        if err:
            raise RuntimeError(f"NVRTC compilation failed ({err}):\n{log.value.decode()[:4000]}")
        if binary:
            nvrtc.nvrtcGetCUBINSize(prog, _c.byref(size))
            buf = _c.create_string_buffer(size.value)
            nvrtc.nvrtcGetCUBIN(prog, buf)
        else:
            nvrtc.nvrtcGetPTXSize(prog, _c.byref(size))
            buf = _c.create_string_buffer(size.value)
            nvrtc.nvrtcGetPTX(prog, buf)
        image = buf.raw
    finally:
        nvrtc.nvrtcDestroyProgram(_c.byref(prog))
    with _lock:
        _images[key] = image
    _disk_write(key, image)
    return image


def cached_images() -> int:
    """How many compiled images the in-process cache holds."""
    with _lock:
        return len(_images)


class _Pushed:
    """Make ``ctx`` current for the duration (a no-op when it already is)."""

    def __init__(self, ctx: int):
        self.ctx = ctx
        self.pushed = False

    def __enter__(self):
        _, cuda = libraries()
        cur = _c.c_void_p()
        _check(cuda.cuCtxGetCurrent(_c.byref(cur)), "cuCtxGetCurrent")
        if (cur.value or 0) != self.ctx:
            _check(cuda.cuCtxPushCurrent_v2(_c.c_void_p(self.ctx)), "cuCtxPushCurrent")
            self.pushed = True
        return self

    def __exit__(self, *exc):
        if self.pushed:
            _, cuda = libraries()
            old = _c.c_void_p()
            cuda.cuCtxPopCurrent_v2(_c.byref(old))
        return False


class Function:
    """A kernel of a loaded :class:`Module`; ``launch`` puts it on torch's current stream."""

    #: ``cuFuncGetAttribute`` codes.
    _ATTRS = {"max_threads": 0, "local_bytes": 3, "registers": 4}

    def __init__(self, module: "Module", name: str):
        _, cuda = libraries()
        self.module = module
        self.name = name
        self.handle = _c.c_void_p()
        with _Pushed(module.ctx):
            _check(cuda.cuModuleGetFunction(_c.byref(self.handle), module.handle, name.encode()),
                   f"cuModuleGetFunction({name})")

    def attribute(self, what: str) -> int:
        _, cuda = libraries()
        v = _c.c_int()
        _check(cuda.cuFuncGetAttribute(_c.byref(v), self._ATTRS[what], self.handle),
               "cuFuncGetAttribute")
        return int(v.value)

    def launch(self, grid: Tuple[int, int, int], block: int, args: Sequence) -> None:
        """``args``: tensors (passed as device pointers), ``int`` (64-bit) or ``float`` (fp32)."""
        _, cuda = libraries()
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(_c.c_void_p(a.data_ptr()))
            elif isinstance(a, float):
                holders.append(_c.c_float(a))
            else:
                holders.append(_c.c_longlong(int(a)))
        params = (_c.c_void_p * len(holders))(
            *[_c.cast(_c.pointer(h), _c.c_void_p) for h in holders])
        stream = _c.c_void_p(torch.cuda.current_stream(self.module.device).cuda_stream)
        with _Pushed(self.module.ctx):
            _check(cuda.cuLaunchKernel(self.handle, grid[0], grid[1], grid[2], block, 1, 1, 0,
                                       stream, params, None), f"cuLaunchKernel({self.name})")


_shared: Dict[Tuple[str, int], "Module"] = {}
_shared_lock = threading.Lock()  # held across a load, so concurrent builders load an image once


def shared_module(image: bytes, device: torch.device) -> "Module":
    """One loaded :class:`Module` per image and device, so building many kernels of one structure loads
    it once (for images whose kernels keep no per-model state in the module). The lookup and the load
    happen under one lock: builders asking at once wait for the first one's module instead of loading
    a copy that would never be unloaded."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (hashlib.sha256(image).hexdigest(), int(index))
    with _shared_lock:
        mod = _shared.get(key)
        if mod is None:
            mod = _shared[key] = Module(image, torch.device("cuda", index))
    return mod


class Module:
    """A compiled image loaded into torch's primary context on ``device``. A module is never unloaded:
    a CUDA graph that captured one of its kernels stays valid for the life of the process."""

    def __init__(self, image: bytes, device: torch.device):
        _, cuda = libraries()
        self.device = torch.device(device)
        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)  # the primary context exists and is current
            ctx = _c.c_void_p()
            _check(cuda.cuCtxGetCurrent(_c.byref(ctx)), "cuCtxGetCurrent")
        self.ctx = int(ctx.value or 0)
        self.handle = _c.c_void_p()
        with _Pushed(self.ctx), _KeepThreadLocale():
            _check(cuda.cuModuleLoadData(_c.byref(self.handle), image), "cuModuleLoadData")

    def function(self, name: str) -> Function:
        return Function(self, name)

    def global_address(self, name: str) -> Tuple[int, int]:
        """``(device address, bytes)`` of a ``__device__`` / ``__constant__`` variable."""
        _, cuda = libraries()
        ptr, size = _c.c_uint64(), _c.c_size_t()
        with _Pushed(self.ctx):
            _check(cuda.cuModuleGetGlobal_v2(_c.byref(ptr), _c.byref(size), self.handle,
                                             name.encode()), f"cuModuleGetGlobal({name})")
        return int(ptr.value), int(size.value)

    def copy_to_global(self, name: str, src: torch.Tensor) -> None:
        """Copy ``src`` (contiguous, on this device) into the module variable ``name``, on torch's
        current stream (stream-ordered, no host synchronisation)."""
        dst, size = self.global_address(name)
        nbytes = src.numel() * src.element_size()
        if nbytes > size:
            raise ValueError(f"{nbytes} bytes do not fit {name} ({size} bytes)")
        _, cuda = libraries()
        stream = _c.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        with _Pushed(self.ctx):
            _check(cuda.cuMemcpyDtoDAsync_v2(dst, src.data_ptr(), nbytes, stream),
                   "cuMemcpyDtoDAsync")
