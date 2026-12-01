/**
 * The audio workers of a talk with the robot.
 */

const RATE = 16000; // what the listener hears at
const FRAME = 512; // samples in a frame sent to the robot

// Bring the microphone down to 16 kHz and post in frames of 16-bit samples
class VoiceCapture extends AudioWorkletProcessor {
    constructor() {
        super();
        // Take this many input samples for each output sample
        this.step = sampleRate / RATE;
        // Track where the next output sample falls between the last two input samples
        this.position = 0;
        this.last = 0;
        // Filter out what 16 kHz cannot hold, with two running means in a row
        this.means = [0, 1].map(() => ({
            samples: new Float32Array(Math.max(1, Math.round(this.step))),
            at: 0,
            sum: 0,
        }));
        this.frame = new Int16Array(FRAME);
        this.filled = 0;
    }

    process(inputs) {
        const input = inputs[0][0];
        if (!input) return true;
        for (let sample of input) {
            for (const mean of this.means) {
                mean.sum += sample - mean.samples[mean.at];
                mean.samples[mean.at] = sample;
                mean.at = (mean.at + 1) % mean.samples.length;
                sample = mean.sum / mean.samples.length;
            }
            while (this.position < 1) {
                const value = this.last + (sample - this.last) * this.position;
                this.frame[this.filled++] = Math.max(-1, Math.min(1, value)) * 32767;
                if (this.filled === FRAME) {
                    this.port.postMessage(this.frame.buffer.slice(0));
                    this.filled = 0;
                }
                this.position += this.step;
            }
            this.position -= 1;
            this.last = sample;
        }
        return true;
    }
}

// Play the samples in the order they come, and silence when there are none
class VoicePlayback extends AudioWorkletProcessor {
    constructor() {
        super();
        this.pieces = [];
        this.at = 0; // how far into the first piece
        this.port.onmessage = (event) => {
            // Drop what has not been played when a reply is stopped
            if (event.data === "drop") {
                this.pieces = [];
                this.at = 0;
            } else {
                this.pieces.push(event.data);
            }
        };
    }

    process(_, outputs) {
        const output = outputs[0][0];
        let filled = 0;
        while (filled < output.length && this.pieces.length) {
            const piece = this.pieces[0];
            const count = Math.min(output.length - filled, piece.length - this.at);
            output.set(piece.subarray(this.at, this.at + count), filled);
            filled += count;
            this.at += count;
            if (this.at === piece.length) {
                this.pieces.shift();
                this.at = 0;
            }
        }
        return true;
    }
}

registerProcessor("voice-capture", VoiceCapture);
registerProcessor("voice-playback", VoicePlayback);
