"""
Diagnostic ByteTrack runner.

Outputs unconfirmed tracks on their first frame, while preserving ByteTrack's
normal confirmation and removal behavior.
"""

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker


def format_output_with_unconfirmed(self):
    return np.asarray(
        [track.result for track in self.tracked_stracks],
        dtype=np.float32,
    )


BYTETracker._format_output = format_output_with_unconfirmed

from run_bytetrack_sequence import main


if __name__ == "__main__":
    print("Diagnostic mode: output unconfirmed tracks")
    main()
