from __future__ import annotations

from kernel_inference.daemon import main  # package dispatch: client verb → client, else → server

raise SystemExit(main(prog="python -m kernel_inference.daemon"))
