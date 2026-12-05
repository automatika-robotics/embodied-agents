std_msgs/Header header

# Audio, whole or as a piece of a stream
uint8[] data         # A sound file with its own header, or raw 16-bit samples
uint32 sample_rate   # Raw samples only. 0 for a sound file
uint8 channels       # Raw samples only
bool stream          # Set to true for a piece of a stream
bool done            # Set to false while more pieces follow
uint32 turn_id       # The user's turn this sound belongs to, 0 when there is none
