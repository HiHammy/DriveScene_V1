"""
Diagnostic ByteTrack runner.

This temporarily changes ByteTrack so newly created tracks are immediately
eligible for output instead of waiting for another successful association.

The installed Ultralytics package is not permanently modified.
"""

from ultralytics.trackers.byte_tracker import STrack


_original_activate = STrack.activate


def activate_immediately(self, kalman_filter, frame_id):
    _original_activate(self, kalman_filter, frame_id)

    # Diagnostic change:
    # Output newly created tracks immediately.
    self.is_activated = True


STrack.activate = activate_immediately

from run_bytetrack_sequence import main


if __name__ == "__main__":
    print("Diagnostic mode: immediate activation of new ByteTrack tracks")
    main()
