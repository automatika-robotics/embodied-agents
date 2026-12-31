/**
 * The audio workers of a talk with the robot.
 */

const RATE = 16000; // what the listener hears at
const FRAME = 512; // samples in a frame sent to the robot
const TAPS = 8; // input samples on each side of an output sample that make it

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

// Play the samples in the order they come, at the rate of this context
class VoicePlayback extends AudioWorkletProcessor {
    constructor() {
        super();
        this.rate = sampleRate; // sample rate of the samples that wait
        this.waiting = new Float32Array(TAPS - 1); // the last samples played, then those to play
        this.position = TAPS - 1; // where the next output sample falls in them
        this.port.onmessage = (event) => {
            const { rate, samples } = event.data;
            // Drop what has not been played when a reply is stopped or its rate changes
            if (event.data === "drop" || rate !== this.rate) {
                this.waiting = new Float32Array(TAPS - 1);
                this.position = TAPS - 1;
            }
            if (!samples) return;
            this.rate = rate;
            // Add the samples to those that wait
            const waiting = new Float32Array(this.waiting.length + samples.length);
            waiting.set(this.waiting);
            waiting.set(samples, this.waiting.length);
            this.waiting = waiting;
        };
    }

    process(_, outputs) {
        const output = outputs[0][0];
        const step = this.rate / sampleRate;
        // Filter out what this context cannot hold, when the samples have a higher rate
        const scale = Math.min(1, 1 / step);
        // Make each output sample from the TAPS samples on each side of it
        for (let n = 0; n < output.length && this.position + TAPS < this.waiting.length; n++) {
            const at = Math.floor(this.position);
            let sum = 0;
            let weights = 0;
            for (let k = at - TAPS + 1; k <= at + TAPS; k++) {
                const x = (k - this.position) * scale;
                const y = x / TAPS;
                // Weigh each by a windowed sinc of its distance to the output sample
                const sines = Math.sin(Math.PI * x) * Math.sin(Math.PI * y);
                const weight = x === 0 ? 1 : sines / (Math.PI * Math.PI * x * y);
                sum += this.waiting[k] * weight;
                weights += weight;
            }
            output[n] = sum / weights;
            this.position += step;
        }
        // Forget the samples that no output sample needs any more
        const played = Math.floor(this.position) - TAPS + 1;
        this.waiting = this.waiting.subarray(played);
        this.position -= played;
        return true;
    }
}

registerProcessor("voice-capture", VoiceCapture);
registerProcessor("voice-playback", VoicePlayback);
