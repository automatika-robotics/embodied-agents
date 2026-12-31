"""Publishing and hearing of voice signals."""

from typing import Callable, Optional

from ..ros import VOICE_SIGNALS_TOPIC, Topic, VoiceSignal


class VoiceSignals:
    """Publishes the voice signals of a component and, with a callback, hears
    those of all components.

    :param node: The component that publishes and hears the signals
    :param callback: Called with each voice signal message that arrives
    """

    def __init__(self, node, callback: Optional[Callable] = None):
        topic = Topic(name=VOICE_SIGNALS_TOPIC, msg_type="VoiceSignal")
        qos = topic.qos_profile.to_ros()
        self._node = node
        self._publisher = node.create_publisher(topic.ros_msg_type, topic.name, qos)
        self._subscriber = (
            node.create_subscription(topic.ros_msg_type, topic.name, callback, qos)
            if callback
            else None
        )

    def publish(
        self, kind: int, turn: int, complete: bool = False, text: str = ""
    ) -> None:
        """Publish a voice signal.

        :param kind: Kind of signal, one of the kinds of VoiceSignal
        :param turn: The user's turn the signal is about
        :param complete: For AGENT_STOPPED, whether the reply was spoken to its end
        :param text: For AGENT_STOPPED, the part of the reply that was spoken
        """
        self._publisher.publish(
            VoiceSignal.convert(
                kind,
                turn_id=turn,
                text=text,
                complete=complete,
                stamp=self._node.get_clock().now().to_msg(),
            )
        )

    def close(self) -> None:
        """Destroy the publisher and the subscriber"""
        self._node.destroy_publisher(self._publisher)
        if self._subscriber:
            self._node.destroy_subscription(self._subscriber)
