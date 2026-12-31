/**
 * The view of a talk with the robot, in the card of the audio input.
 */
const agentsVoiceView = (() => {
    // What each kind of voice signal changes
    const CHANGES = {
        1: { user: true }, // the user started speaking
        3: { user: false, awaited: true }, // the user's turn is over
        4: { user: false, awaited: false }, // the user's speech was dismissed
        6: { agent: true, awaited: false }, // the first sound of a reply
        7: { agent: false }, // the reply ended
    };
    const WORDS = {
        starting: "Starting",
        ready: "Ready",
        listening: "Listening",
        thinking: "Thinking",
        speaking: "Speaking",
    };
    const BANDS = 48; // parts of the spectrum that the ring shows
    const MARKS = 120; // marks around the ring
    let view = null; // the view that is open, if any

    // Load the styles of the view with the page
    const styles = document.createElement("link");
    styles.rel = "stylesheet";
    styles.href = "ext/agents/voice.css";
    document.head.append(styles);

    // Lay the cards of the page out again, as the view changes the size of its card
    const layout = () => typeof updateMasonryLayout === "function" && updateMasonryLayout();

    /** Open the view in `card`. `onMute` gets whether the user mutes, `onEnd` ends the talk */
    function open(card, onMute, onEnd) {
        const root = document.createElement("div");
        root.className = "agents-voice";
        root.innerHTML = `
            <canvas aria-hidden="true"></canvas>
            <p role="status"></p>
            <ul></ul>
            <div>
                <button name="mute" title="Mute" aria-pressed="false" disabled>
                    <uk-icon icon="mic"></uk-icon>
                </button>
                <button name="end" title="End the talk"><uk-icon icon="x"></uk-icon></button>
            </div>`;
        card.append(root);
        layout();

        const [mute, end] = root.querySelectorAll("button");
        mute.onclick = () => {
            const muted = mute.getAttribute("aria-pressed") !== "true";
            mute.setAttribute("aria-pressed", muted);
            mute.querySelector("uk-icon").setAttribute("icon", muted ? "mic-off" : "mic");
            onMute(muted);
        };
        end.onclick = () => onEnd();
        root.onkeydown = (event) => {
            if (event.key === "Escape") onEnd();
        };
        end.focus({ preventScroll: true });

        // Read a color of the web UI, which changes with its theme
        const style = getComputedStyle(root);
        const color = (name) => {
            const hex = parseInt(style.getPropertyValue(name).trim().slice(1), 16);
            return [hex >> 16, (hex >> 8) & 255, hex & 255];
        };
        view = {
            root,
            word: root.querySelector("p"),
            captions: root.querySelector("ul"),
            writing: {}, // the caption of each topic whose text is not done
            pen: root.querySelector("canvas").getContext("2d"),
            color,
            still: matchMedia("(prefers-reduced-motion: reduce)").matches,
            user: false, // whether the user speaks
            agent: false, // whether the robot speaks
            awaited: false, // whether a reply is awaited
            heard: null, // the sound of the microphone
            said: null, // the sound of the robot's voice
            level: 0, // loudness of the voice that the ring follows
            spectrum: new Float32Array(BANDS), // and its spectrum
        };
        requestAnimationFrame(draw);
    }

    /** Follow the sound of the microphone and of the robot's voice, once the talk is on */
    function listen(heard, said) {
        if (!view) return;
        for (const sound of [heard, said]) {
            sound.fftSize = 1024;
            sound.smoothingTimeConstant = 0.55;
        }
        Object.assign(view, { heard, said });
        view.root.querySelector("button").disabled = false;
    }

    /** Take a voice signal of the robot, by its kind */
    function signal(kind) {
        if (view) Object.assign(view, CHANGES[kind]);
    }

    /** Show a text of the talk as a caption, under the name of the component it is from */
    function caption({ topic, source, text, done }) {
        if (!view) return;
        // Go on with the caption of a text that is still being written
        let line = view.writing[topic];
        if (!line) {
            line = document.createElement("li");
            line.innerHTML = "<small></small><span></span>";
            line.firstChild.textContent = source;
            view.captions.append(line);
            // Keep the last two
            if (view.captions.children.length > 2) view.captions.firstChild.remove();
        }
        line.lastChild.textContent = text;
        view.writing[topic] = done ? null : line;
    }

    /** Close the view */
    function close(why) {
        if (!view) return;
        const { root, word } = view;
        view = null;
        // Show why the talk ended before closing, when it is not the user who ended it
        setTimeout(
            () => {
                root.remove();
                layout();
            },
            why ? 2500 : 0
        );
        root.dataset.state = "ended";
        word.textContent = why || "";
    }

    function draw(now) {
        if (!view) return;
        const { root, word, pen, color, still, spectrum } = view;
        let state = "ready";
        if (!view.heard) state = "starting";
        else if (view.user) state = "listening";
        else if (view.agent) state = "speaking";
        else if (view.awaited) state = "thinking";
        if (root.dataset.state !== state) {
            root.dataset.state = state;
            word.textContent = WORDS[state];
        }
        const quiet = state === "ready" || state === "starting";

        // Take the loudness and the spectrum of who speaks
        const sound = { listening: view.heard, speaking: view.said }[state];
        let loud = 0;
        const bands = new Float32Array(BANDS);
        if (sound) {
            const wave = new Float32Array(sound.fftSize);
            sound.getFloatTimeDomainData(wave);
            const power = wave.reduce((sum, sample) => sum + sample * sample, 0) / wave.length;
            loud = Math.min(1, Math.max(0, (10 * Math.log10(power + 1e-12) + 58) / 40));
            // Use the lower quarter of the spectrum, where speech lies
            const bins = new Uint8Array(sound.frequencyBinCount);
            sound.getByteFrequencyData(bins);
            for (let i = 0; i < BANDS; i++) {
                bands[i] = bins[Math.floor(((i / BANDS) * bins.length) / 4)] / 255;
            }
        }
        // Rise fast and fall slowly, as a voice does
        view.level += (loud - view.level) * (loud > view.level ? 0.45 : 0.1);
        for (let i = 0; i < BANDS; i++) spectrum[i] += (bands[i] - spectrum[i]) * 0.4;
        const level = view.level;

        // Fit the drawing to the size of the canvas on the screen
        const size = pen.canvas.clientWidth;
        const ratio = Math.min(devicePixelRatio || 1, 2.5);
        const pixels = Math.round(size * ratio);
        if (pen.canvas.width !== pixels || pen.canvas.height !== pixels) {
            pen.canvas.width = pen.canvas.height = pixels;
        }
        pen.setTransform(ratio, 0, 0, ratio, 0, 0);
        pen.clearRect(0, 0, size, size);

        // Color by who speaks, and go from one to the other while the robot thinks
        const time = now / 1000;
        const mix = (Math.sin(time * 2.2) + 1) / 2;
        const user = color("--secondary-color");
        const agent = color("--primary-color");
        const rgb = {
            listening: user,
            speaking: agent,
            thinking: user.map((v, i) => Math.round(v * (1 - mix) + agent[i] * mix)),
        }[state];
        const ink = (alpha) => `rgba(${(rgb || color("--text-main")).join(", ")}, ${alpha})`;

        // Draw the marks of the ring, which reach out with the voice
        const center = size / 2;
        const inner = center * 0.56;
        pen.lineCap = "round";
        pen.lineWidth = Math.max(1.5, center * 0.014);
        for (let i = 0; i < MARKS; i++) {
            const angle = (i / MARKS) * Math.PI * 2 - Math.PI / 2;
            // Lay the spectrum out from the top down both sides
            const side = i < MARKS / 2 ? i : MARKS - i;
            const band = spectrum[Math.min(BANDS - 1, Math.floor((side / (MARKS / 2)) * BANDS))];
            let reach = 0.05 + band * 0.42 * (0.4 + level);
            let alpha = 0.35 + band * 0.65;
            if (quiet) {
                // Breathe slowly while nobody speaks
                reach = 0.05 + 0.012 * Math.sin((still ? 0 : time) * 1.3 + i * 0.2);
                alpha = 0.28;
            }
            if (state === "thinking") {
                // Sweep around the ring, as a scan does
                const sweep = ((time * (still ? 0.4 : 1.5)) % (Math.PI * 2)) - Math.PI / 2;
                const away = Math.abs(Math.atan2(Math.sin(angle - sweep), Math.cos(angle - sweep)));
                const near = Math.max(0, 1 - away / 1.1);
                reach = 0.05 + near * near * 0.2;
                alpha = 0.22 + near * 0.78;
            }
            const outer = inner + center * reach;
            pen.strokeStyle = ink(alpha);
            pen.beginPath();
            pen.moveTo(center + Math.cos(angle) * inner, center + Math.sin(angle) * inner);
            pen.lineTo(center + Math.cos(angle) * outer, center + Math.sin(angle) * outer);
            pen.stroke();
        }
        // Draw the circle inside the ring, and the core that grows with the voice
        pen.beginPath();
        pen.arc(center, center, inner * (0.9 - level * 0.05), 0, Math.PI * 2);
        pen.strokeStyle = ink(0.22);
        pen.lineWidth = 1;
        pen.stroke();
        pen.beginPath();
        pen.arc(center, center, center * (0.035 + level * 0.07), 0, Math.PI * 2);
        pen.fillStyle = ink(quiet ? 0.4 : 0.95);
        pen.fill();

        requestAnimationFrame(draw);
    }

    return { open, listen, signal, caption, close };
})();
