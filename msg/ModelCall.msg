std_msgs/Header header  # When the request was made or when the answer arrived

# The request of a model call or the answer to it
uint8 REQUEST=0
uint8 RESPONSE=1

uint8 kind
uint64 call_id  # Pairs a request with its answer, counts up for each component
unique_identifier_msgs/UUID goal_id  # Goal of the component's action that the call was made for, all zero when there is none
string model    # Checkpoint of the model called
string content  # JSON. REQUEST: the input of the call (images, sound and video replaced by notes). RESPONSE: the output and the tool calls
string[] input_topics                    # REQUEST: the topic of each image, sound or video sent in the call
builtin_interfaces/Time[] input_stamps   # REQUEST: the stamp of each, as on its topic
bool success    # RESPONSE: false when the call failed or timed out
