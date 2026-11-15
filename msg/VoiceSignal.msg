std_msgs/Header header

# A change in a spoken conversation, from the components that listen and speak
uint8 USER_STARTED=1    # The user started speaking
uint8 USER_STOPPED=2    # The user stopped speaking
uint8 TURN_ENDED=3      # The user's turn is over
uint8 TURN_CANCELLED=4  # The user went on speaking after their turn was taken as over
uint8 INTERRUPTED=5     # The user spoke over the agent, whose reply should stop
uint8 AGENT_STARTED=6   # The first sound of a reply was played
uint8 AGENT_STOPPED=7   # A reply ended or was cut short

uint8 kind
uint32 turn_id  # The user's turn this is about, 0 when there is none
string text     # AGENT_STOPPED: the part of the reply that was spoken
bool complete   # AGENT_STOPPED: whether the reply was spoken to its end
