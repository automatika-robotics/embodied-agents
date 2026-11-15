std_msgs/Header header

# String with streaming attributes
bool stream  # Set to true for streaming responses
bool done    # Set to false when streaming response is on-going
uint32 turn_id  # The user's turn this text belongs to, 0 when there is none
uint32 seq      # Position of this chunk in its stream, counted from 0
string data
string speaker   # Who spoke, empty when unknown
string language  # Language code of the text, empty when unknown
string emotion   # Tone of the speech, empty when unknown
