/**
 * Talking with the robot in real time from the browser, over the voice websocket of
 * embodied-agents (/api/agents/voice). The microphone goes up as 16 kHz frames, and
 * what the robot says is played as it arrives.
 */
const agentsVoice = (() => {
    const AGENT_STOPPED = 7; // the kind of the voice signal for a reply that ended
    const WORKLET = "ext/agents/voice_worklet.js";
    let talk = null; // the talk going on, if any

    async function start(current) {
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
        // Cut the microphone into frames for the robot
        const frames = new AudioWorkletNode(current.audio, "voice-capture");
        // Lead the frames to the output through a silent gain, so that the node runs
        const silent = current.audio.createGain();
        silent.gain.value = 0;
        current.audio.createMediaStreamSource(current.microphone).connect(frames).connect(silent);
        silent.connect(current.audio.destination);
        // Play what the robot says
        const player = new AudioWorkletNode(current.audio, "voice-playback");
        player.connect(current.audio.destination);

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
            } else if (message.kind === AGENT_STOPPED && !message.complete) {
                player.port.postMessage("drop");
            }
        }

        socket.onmessage = (event) => receive(event.data);
        socket.onclose = () => stop("The talk has ended");
    }

    function stop(why) {
        if (!talk) return;
        const ended = talk;
        talk = null;
        if (ended.microphone) ended.microphone.getTracks().forEach((track) => track.stop());
        if (ended.socket) {
            ended.socket.onclose = null;
            ended.socket.close();
        }
        if (ended.audio) ended.audio.close();
        ended.button.querySelector("uk-icon").setAttribute("icon", "audio-lines");
        ended.button.title = why || "Talk";
    }

    /** Start a talk with the robot, or end the one going on. Called by the button */
    async function toggle(button) {
        if (talk) {
            stop();
            return;
        }
        talk = { button };
        // Disable the button while the talk starts, against a second start
        button.disabled = true;
        try {
            await start(talk);
            button.querySelector("uk-icon").setAttribute("icon", "square");
            button.title = "End the talk";
        } catch (error) {
            console.error("The talk could not start:", error);
            stop(`The talk could not start: ${error.message}`);
        }
        button.disabled = false;
    }

    return { toggle, stop };
})();
