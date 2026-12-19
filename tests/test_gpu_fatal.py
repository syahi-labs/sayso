"""Which exceptions mean the CUDA context is poisoned and the process must be replaced.
Only fake exceptions here: no GPU, no CTranslate2, no torch."""
import pytest

from sayso.gpu_fatal import classify_gpu_error, is_fatal_gpu_error


class OutOfMemoryError(Exception):
    """Stands in for torch.cuda.OutOfMemoryError: matched on module and class name."""


OutOfMemoryError.__module__ = "torch.cuda"


class TorchRootOOM(Exception):
    """torch 2.5+ words it as torch.OutOfMemoryError (module root "torch")."""


TorchRootOOM.__name__ = "OutOfMemoryError"
TorchRootOOM.__module__ = "torch"


class LookalikeOOM(Exception):
    """A module that merely has "torch" inside its name is not torch."""


LookalikeOOM.__name__ = "OutOfMemoryError"
LookalikeOOM.__module__ = "not_torch_cuda_thing"


class HostOutOfMemory(Exception):
    pass


HostOutOfMemory.__name__ = "OutOfMemoryError"
HostOutOfMemory.__module__ = "some_other_lib"


@pytest.mark.parametrize("message", [
    "CUDA failed with error out of memory",
    "CUDA failed with error an illegal memory access was encountered",
    "CUDA out of memory. Tried to allocate 2.00 GiB",
    "CUDA error: out of memory",
    "CUDA error: invalid device ordinal",
    "cudaErrorInvalidDevice: invalid device ordinal",
    "invalid device ordinal",
    "cuda error: device-side assert triggered",
    "cuBLAS failed: CUBLAS_STATUS_ALLOC_FAILED",
    "CUBLAS_STATUS_NOT_INITIALIZED",
    "cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
    "cudaErrorMemoryAllocation",
    "cudaErrorIllegalAddress",
    "cudaErrorLaunchFailure: unspecified launch failure",
])
def test_cuda_messages_are_fatal(message):
    assert is_fatal_gpu_error(RuntimeError(message)) is True
    assert classify_gpu_error(RuntimeError(message))


def test_the_match_is_case_insensitive():
    assert is_fatal_gpu_error(RuntimeError("Cuda Failed With Error Out Of Memory")) is True


def test_torch_style_oom_type_is_fatal_even_with_an_empty_message():
    assert is_fatal_gpu_error(OutOfMemoryError()) is True


def test_torch_root_module_oom_type_is_fatal():
    assert is_fatal_gpu_error(TorchRootOOM()) is True


def test_a_setup_fault_on_the_outer_exception_does_not_hide_a_fatal_cause():
    try:
        try:
            raise RuntimeError("CUDA failed with error out of memory")
        except RuntimeError as inner:
            raise RuntimeError("no CUDA-capable device is detected") from inner
    except RuntimeError as outer:
        assert is_fatal_gpu_error(outer) is True


def test_a_cause_in_the_chain_counts():
    try:
        try:
            raise RuntimeError("CUDA failed with error out of memory")
        except RuntimeError as inner:
            raise ValueError("decode step failed") from inner
    except ValueError as outer:
        assert is_fatal_gpu_error(outer) is True


def test_an_implicit_context_in_the_chain_counts():
    try:
        try:
            raise RuntimeError("invalid device ordinal")
        except RuntimeError:
            raise KeyError("cleanup failed")
    except KeyError as outer:
        assert is_fatal_gpu_error(outer) is True


@pytest.mark.parametrize("exc", [
    ValueError("audio too short"),
    RuntimeError("could not decode the upload"),
    RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"),
    MemoryError("out of memory"),
    RuntimeError("out of memory"),
    RuntimeError("process out of memory while reading the upload"),
    RuntimeError("cuda"),
    # setup faults a restart cannot fix: excluded even from the CTranslate2 catch-all
    RuntimeError("CUDA failed with error CUDA driver version is insufficient for CUDA runtime version"),
    RuntimeError("CUDA failed with error no CUDA-capable device is detected"),
    RuntimeError("cudaErrorNoDevice: no CUDA-capable device is detected"),
    RuntimeError("cudaErrorInsufficientDriver"),
    # an architecture mismatch, not a lost device
    RuntimeError("CUDA error: invalid device function"),
    RuntimeError("cudaErrorInvalidDeviceFunction: invalid device function"),
    LookalikeOOM(),
    RuntimeError("the device ordinal of the speaker is 3"),
    RuntimeError(""),
    HostOutOfMemory(),
    TimeoutError("timed out"),
    KeyboardInterrupt(),
])
def test_ordinary_errors_are_not_fatal(exc):
    assert is_fatal_gpu_error(exc) is False
    assert classify_gpu_error(exc) is None


def test_a_cyclic_chain_terminates():
    a = RuntimeError("one")
    b = RuntimeError("two")
    a.__cause__, b.__cause__ = b, a
    assert is_fatal_gpu_error(a) is False


def test_classification_names_the_signature_and_never_echoes_the_message():
    sig = classify_gpu_error(RuntimeError("CUDA failed with error out of memory; text=secret words"))
    assert sig and "secret" not in sig
