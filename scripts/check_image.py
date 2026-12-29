"""Check the installed runtime without downloading weights or needing a GPU."""

import sys

from wyoming.zeroconf import HomeAssistantZeroconf

from thstt.backends.typhoon import TyphoonBackend
from thstt.info import make_info


def main(variant: str) -> None:
    backend = TyphoonBackend()
    torch, asr_model = backend._dependencies()
    expected_cuda = {"cpu": None, "cu128": "12.8"}[variant]
    if torch.version.cuda != expected_cuda:
        raise RuntimeError(f"{variant} image has unexpected torch {torch.__version__}")
    if not make_info(backend).asr:
        raise RuntimeError("Missing Wyoming ASR metadata")
    print(f"Verified torch {torch.__version__}, {asr_model}, {HomeAssistantZeroconf}")


if __name__ == "__main__":
    main(sys.argv[1])
