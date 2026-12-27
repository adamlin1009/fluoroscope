"""Materialize the GPU software image without allocating a GPU."""

from hydrate import charged_app
import platform_jobs
import budget

if __name__ == "__main__":
    with charged_app(platform_jobs.app, "image-preflight"):
        print("Materialized", platform_jobs.image.object_id)
    budget.report()
