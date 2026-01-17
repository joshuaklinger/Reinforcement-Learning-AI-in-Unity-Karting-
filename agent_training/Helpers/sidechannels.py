from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.side_channel import SideChannel, IncomingMessage
import uuid
import struct

class GlobalPositionSideChannel(SideChannel):
    def __init__(self):
        self.position_x = 0
        self.position_y = 0
        self.position_z = 0
        super().__init__(uuid.UUID("12345678-1234-1234-1234-123456789abc"))  # Replace with your specific GUID

    def on_message_received(self, msg: IncomingMessage) -> None:
        self.position_x = msg.read_float32()
        self.position_y = msg.read_float32()
        self.position_z = msg.read_float32()
        # print(f"Received global position: ({self.position_x}, {self.position_y}, {self.position_z})")


    def send_global_position(self, position):
        data = struct.pack('fff', position[0], position[1], position[2])
        super().queue_message_to_send(data)

    def get_global_position(self):
        return (self.position_x, self.position_y, self.position_z) 

class CheckpointIndexSideChannel(SideChannel):
    def __init__(self):
        self.checkpoint_index = -1
        super().__init__(uuid.UUID("12345678-1234-1234-1234-123456789abd"))  # Replace with your specific GUID

    def on_message_received(self, msg: IncomingMessage) -> None:
        self.checkpoint_index  = msg.read_float32()
        # print(f"Last hit checkpoint: {self.checkpoint_index}")


    def send_global_position(self):
        pass

    def get_last_hit_checkpoint_index(self):
        return self.checkpoint_index
    
class HitObjectSideChannel(SideChannel):
    def __init__(self):
        self.current_hit = 0
        super().__init__(uuid.UUID("12345678-1234-1234-1234-123456789abe"))  # Replace with your specific GUID

    def on_message_received(self, msg: IncomingMessage) -> None:
        self.current_hit  = msg.read_float32()
        # print(f"Last hit checkpoint: {self.checkpoint_index}")

    def get_current_hit_status(self):
        return self.current_hit
