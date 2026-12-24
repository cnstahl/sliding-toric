"""Save a matplotlib figure as img/<name>.pdf (for the report) and preview/<name>.png (quick look)."""
import os

def save(fig, name, dpi=150, **kw):
    name = os.path.splitext(os.path.basename(name))[0]
    for d in ("img", "preview"): os.makedirs(d, exist_ok=True)
    fig.savefig(f"img/{name}.pdf", **kw)
    fig.savefig(f"preview/{name}.png", dpi=dpi, **kw)
    print(f"wrote img/{name}.pdf and preview/{name}.png")
