"""Test event reporting system for image matching.

This test verifies that MATCH_ATTEMPTED events are emitted with complete data
including confidence, sizes and threshold - even when matches fail to meet the
similarity threshold. The confidence is that of the best match, 0.0 if there is none:
the event does not report the best score of a miss.
"""

import numpy as np

from qontinui import Find, Image
from qontinui.reporting import (
    Event,
    EventCollector,
    EventType,
    get_event_registry,
    register_callback,
)


class TestEventReporting:
    """Test suite for event reporting during image matching."""

    def setup_method(self):
        """Clear event registry before each test."""
        registry = get_event_registry()
        registry.clear()
        registry.enable()

    def teardown_method(self):
        """Clear event registry after each test."""
        registry = get_event_registry()
        registry.clear()

    async def test_match_attempted_event_emitted_with_full_data(self):
        """A search that finds nothing is reported, with sizes and threshold."""
        # Create a simple test image (small red square)
        test_image_data = np.zeros((50, 60, 3), dtype=np.uint8)
        test_image_data[10:40, 10:40] = [255, 0, 0]  # Red square
        test_image = Image.from_numpy(test_image_data, name="test-red-square")

        # Create a screenshot that doesn't contain the image (all blue)
        screenshot_data = np.zeros((1920, 1080, 3), dtype=np.uint8)
        screenshot_data[:, :] = [0, 0, 255]  # All blue
        screenshot = Image.from_numpy(screenshot_data)

        # Set up event collector
        events_received = []

        def collect_event(event: Event):
            """Collect events for verification."""
            print(
                f"[TEST] Event received: type={event.type}, data keys={list(event.data.keys())}"
            )
            print(f"[TEST] Event data: {event.data}")
            events_received.append(event)

        register_callback(EventType.MATCH_ATTEMPTED, collect_event)

        # Verify callback is registered
        registry = get_event_registry()
        assert registry.has_listeners, "Event registry should have listeners"

        # Execute find operation with high threshold (should fail to match)
        print("[TEST] Starting Find operation...")
        results = (
            await Find(test_image).similarity(0.90).screenshot(screenshot).execute()
        )
        print(
            f"[TEST] Find completed, matches: {len(results.matches) if results.matches else 0}"
        )

        # ASSERTION 1: Event should be emitted
        assert len(events_received) > 0, (
            "MATCH_ATTEMPTED event should be emitted even when no match found. "
            f"Events received: {len(events_received)}"
        )

        # ASSERTION 2: Event should have complete data
        event = events_received[0]
        event_data = event.data

        assert event_data["pattern_name"] == "test-red-square"
        # Sizes are (width, height), where the shape of an array is (height, width)
        assert event_data["template_size"] == (60, 50)
        assert event_data["screenshot_size"] == (1080, 1920)
        assert event_data["threshold"] == 0.90
        assert event_data["found"] is False
        assert event_data["confidence"] == 0.0

    async def test_match_attempted_event_with_successful_match(self):
        """Test that MATCH_ATTEMPTED events are emitted even for successful matches."""
        # Create identical template and screenshot
        test_image_data = np.zeros((50, 60, 3), dtype=np.uint8)
        test_image_data[10:40, 10:40] = [255, 0, 0]  # Red square
        test_image = Image.from_numpy(test_image_data, name="test-red-square")

        # Create screenshot that contains the exact image
        screenshot_data = np.zeros((200, 200, 3), dtype=np.uint8)
        screenshot_data[0:50, 0:60] = test_image_data  # Place template at top-left
        screenshot = Image.from_numpy(screenshot_data)

        # Set up event collector
        events_received = []

        def collect_event(event: Event):
            events_received.append(event)

        register_callback(EventType.MATCH_ATTEMPTED, collect_event)

        # Execute find operation with low threshold (should succeed)
        await Find(test_image).similarity(0.70).screenshot(screenshot).execute()

        # Event should be emitted
        assert (
            len(events_received) > 0
        ), "MATCH_ATTEMPTED event should be emitted for successful matches"

        event_data = events_received[0].data

        assert event_data["found"] is True
        assert event_data["confidence"] > 0.95
        assert event_data["threshold"] == 0.70
        assert event_data["template_size"] == (60, 50)
        assert event_data["screenshot_size"] == (200, 200)

    async def test_event_collector_captures_match_attempts(self):
        """Test using EventCollector to capture MATCH_ATTEMPTED events."""
        # Create test image
        test_image_data = np.zeros((30, 30, 3), dtype=np.uint8)
        test_image_data[5:25, 5:25] = [0, 255, 0]  # Green square
        test_image = Image.from_numpy(test_image_data, name="green-square")

        # Create non-matching screenshot
        screenshot_data = np.full((100, 100, 3), 128, dtype=np.uint8)  # Gray
        screenshot = Image.from_numpy(screenshot_data)

        # Use EventCollector
        with EventCollector([EventType.MATCH_ATTEMPTED]) as collector:
            await Find(test_image).similarity(0.85).screenshot(screenshot).execute()

        # Verify events were collected
        events = collector.get_events()
        assert len(events) > 0, "EventCollector should capture MATCH_ATTEMPTED events"

        event_data = events[0].data
        assert event_data["pattern_name"] == "green-square"
        assert event_data["template_size"] == (30, 30)
        assert event_data["found"] is False
