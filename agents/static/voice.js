/**
 * Talking with the robot in real time from the browser, over the voice websocket of
 * embodied-agents (/api/agents/voice). The microphone goes up as 16 kHz frames, and
 * what the robot says is played as it arrives.
 */
const agentsVoice = (() => {
    const AGENT_STOPPED = 7; // the kind of the voice signal for a reply that ended
    const WORKLET = "ext/agents/voice_worklet.js";
    let talk = null; // the talk going on, if any

    async function connect(current) {
        current.microphone = await navigator.mediaDevices.getUserMedia({
            // Setup echo cancellation 
            audio: {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
                channelCount: 1,
            },
        });
        // Use one audio context for the microphone and the robot's voice
        current.audio = new AudioContext();
        await current.audio.audioWorklet.addModule(WORKLET);
        // Stop here if the talk was ended while it started
        if (talk !== current) return release(current);
        // Cut the microphone into frames for the robot
        const frames = new AudioWorkletNode(current.audio, "voice-capture");
        // Lead the frames to the output through a silent gain, so that the node runs
        const silent = current.audio.createGain();
        silent.gain.value = 0;
        const source = current.audio.createMediaStreamSource(current.microphone);
        source.connect(frames).connect(silent);
        silent.connect(current.audio.destination);
        // Play what the robot says
        const player = new AudioWorkletNode(current.audio, "voice-playback");
        player.connect(current.audio.destination);
        // Let the view follow the sound of the microphone and of the robot's voice
        const heard = current.audio.createAnalyser();
        source.connect(heard);
        const said = current.audio.createAnalyser();
        player.connect(said);

        // Open the websocket last
        const scheme = location.protocol === "https:" ? "wss:" : "ws:";
        const socket = new WebSocket(`${scheme}//${location.host}/api/agents/voice?talk=1`);
        socket.binaryType = "arraybuffer";
        current.socket = socket;
        frames.port.onmessage = (event) => {
            if (socket.readyState === WebSocket.OPEN) socket.send(event.data);
        };

        function receive(data) {
            if (typeof data !== "string") {
                // Read the params and samples 
                const header = new DataView(data);
                const channels = header.getUint8(8) || 1;
                const pcm = new Int16Array(data, 12);
                if (!pcm.length) return; // skip the end of a reply, it has no audio
                const samples = new Float32Array(pcm.length / channels);
                for (let i = 0; i < samples.length; i++) samples[i] = pcm[i * channels] / 32768;
                player.port.postMessage({ rate: header.getUint32(0, true), samples });
                return;
            }
            const message = JSON.parse(data);
            if (message.talker === false) {
                stop("Someone else is talking with the robot");
            } else if (message.talker) {
                // Show the talk as ready once the robot hears this client
                agentsVoiceView.listen(heard, said);
            } else if (message.kind === AGENT_STOPPED && !message.complete) {
                player.port.postMessage("drop");
            }
            agentsVoiceView.signal(message.kind);
            if (message.topic) agentsVoiceView.caption(message);
        }

        socket.onmessage = (event) => receive(event.data);
        socket.onclose = () => stop("The talk has ended");
    }

    // Close the microphone, the websocket and the audio of a talk
    function release(ended) {
        if (ended.microphone) ended.microphone.getTracks().forEach((track) => track.stop());
        if (ended.socket) {
            ended.socket.onclose = null;
            ended.socket.close();
        }
        if (ended.audio && ended.audio.state !== "closed") ended.audio.close();
    }

    /** End the talk. Give the reason when it is not the user who ends it */
    function stop(why) {
        if (!talk) return;
        const ended = talk;
        talk = null;
        release(ended);
        agentsVoiceView.close(why);
    }

    /** Silence the microphone, or let it be heard again */
    function mute(muted) {
        talk.microphone.getAudioTracks()[0].enabled = !muted;
    }

    /** Start a talk with the robot, in its view. Called by the button */
    async function start(button) {
        if (talk) return;
        const current = {};
        talk = current;
        agentsVoiceView.open(button.closest(".agents-voice-input"), mute, stop);
        try {
            await connect(current);
        } catch (error) {
            console.error("The talk could not start:", error);
            release(current);
            if (talk === current) stop(`The talk could not start: ${error.message}`);
        }
    }

    return { start, stop };
})();
