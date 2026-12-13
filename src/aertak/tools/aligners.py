"""The photo aligners: Keystone from the photos' GPS and angles, or from the matches alone."""
from aertak.tools.base import ALIGN, Setting, Tool

SETTINGS = (
    Setting("image_size", "Training photo size", 1600, minimum=800, maximum=6000, advanced=True,
            about="Longest side, in pixels, of the photos the model trains on."),
    Setting("video_stride", "Use every Nth video frame", 2, minimum=1, maximum=50, advanced=True),
)


def _run(name: str):
    def run(job) -> None:
        from aertak.work.alignment import align
        align(job, name)
    return run


TOOLS = (
    Tool(name="keystone", title="Keystone", step=ALIGN, run=_run("keystone"), settings=SETTINGS,
         about="Fastest: starts from the photos' GPS and camera angles and adjusts them on the GPU.",
         licence="MIT (Keystone)", gpu_gb=lambda facts: 8.0),
    Tool(name="global", title="Keystone from the matches", step=ALIGN, run=_run("global"), settings=SETTINGS,
         about="For photos that do not record the camera's angles: starts from the matches and GPS.",
         licence="MIT (Keystone)", gpu_gb=lambda facts: 8.0),
)
