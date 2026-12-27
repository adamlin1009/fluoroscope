"""Development-only BF16 replay. No labels, new task inputs or reader data."""

from binding import V, R, digest, must
import ledger
import whitebox_jobs as cloud
from studies.review_value.whitebox import prepare
from studies.review_value.whitebox.worker import save, encode, sha

DEST = R / "replay"
PAYLOAD = "7d18922bf43b7cc6b57f75deb5c10251a42d8b43ad3d6467209fb11ad9171d1e"
WORKER = "9a2a5bc078d7869ae4959b1c23066659a6a8a1549563547a3422e201f5c944d7"


def main():
    must(digest(V / "whitebox/worker.py") == WORKER, "replay changed")
    packet = prepare.build(DEST)
    must(sha(packet) == PAYLOAD, "wrong replay payload")
    if not (DEST / "complete.json").exists():
        with ledger.application(cloud.app, "build-replay"):
            with ledger.reserve("L40S", "dev-replay", 1800, cloud.app.app_id) as (r, receipt):
                notes, blocks = cloud.replay.with_options(timeout=1500).remote(
                    packet, r["cutoff"] - 45
                )
                must(notes["job"] == PAYLOAD and notes["worker"] == WORKER, "worker identity")
                for i, (h, b) in enumerate(zip(notes["blocks"], blocks, strict=True)):
                    must(sha(b) == h, "block mismatch")
                    save(DEST / f"block-{i:03}.npz", b)
                save(DEST / f"reply-{r['id']}.json", encode(notes))
                receipt.update(
                    seconds=notes["elapsed_s"], complete=notes["complete"], blocks=len(blocks)
                )
                if notes["complete"]:
                    save(DEST / "complete.json", encode(notes))
    print(prepare.verify(DEST))
    ledger.snapshot()


if __name__ == "__main__":
    main()
