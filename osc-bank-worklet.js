// osc-bank-worklet.js
// 49-sine oscillator bank, interpolates between 3 galaxies (freq+gain banks)
// using weights sent from main thread.

class OscBankProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.sr = sampleRate;

    this.N = 49;

    // 3 target banks
    this.f0 = new Float32Array(this.N);
    this.f1 = new Float32Array(this.N);
    this.f2 = new Float32Array(this.N);

    this.g0 = new Float32Array(this.N);
    this.g1 = new Float32Array(this.N);
    this.g2 = new Float32Array(this.N);

    // smoothed current
    this.freqNow = new Float32Array(this.N);
    this.gainNow = new Float32Array(this.N);

    // phase accumulators
    this.phase = new Float32Array(this.N);

    // weights
    this.w = [1/3, 1/3, 1/3];

    // output controls
    this.outGain = 0.2;   // overall level of sines
    this.wet = 1.0;       // 1=only sines (it’s a generator anyway; keep for convenience)

    // smoothing (one-pole)
    this.freqAlpha = 0.985;
    this.gainAlpha = 0.985;

    this.ready = false;

    this._meterAcc = 0;
    this._meterCount = 0;

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg) return;

      if (msg.type === "setWeights") {
        const w = msg.weights;
        if (w && w.length === 3) {
          const s = w[0] + w[1] + w[2] + 1e-12;
          this.w = [w[0]/s, w[1]/s, w[2]/s];
        }
        return;
      }

      if (msg.type === "setSmoothing") {
        if (Number.isFinite(msg.freqAlpha)) this.freqAlpha = Math.max(0, Math.min(0.9999, msg.freqAlpha));
        if (Number.isFinite(msg.gainAlpha)) this.gainAlpha = Math.max(0, Math.min(0.9999, msg.gainAlpha));
        return;
      }

      if (msg.type === "setParams") {
        if (Number.isFinite(msg.outGain)) this.outGain = Math.max(0, msg.outGain);
        if (Number.isFinite(msg.wet)) this.wet = Math.max(0, Math.min(1, msg.wet));
        return;
      }

      if (msg.type === "setBank") {
        const b0 = msg.bank0, b1 = msg.bank1, b2 = msg.bank2;
        if (!b0 || !b1 || !b2) {
          this.port.postMessage({ type: "error", message: "setBank requires bank0/bank1/bank2" });
          return;
        }
        const f0 = b0.freqs, f1 = b1.freqs, f2 = b2.freqs;
        const g0 = b0.gains, g1 = b1.gains, g2 = b2.gains;
        if (!f0 || !f1 || !f2 || !g0 || !g1 || !g2) {
          this.port.postMessage({ type: "error", message: "Each bank needs freqs and gains arrays" });
          return;
        }

        for (let i = 0; i < this.N; i++) {
          this.f0[i] = +f0[i] || 220;
          this.f1[i] = +f1[i] || 220;
          this.f2[i] = +f2[i] || 220;

          this.g0[i] = +g0[i] || 0;
          this.g1[i] = +g1[i] || 0;
          this.g2[i] = +g2[i] || 0;
        }

        // init on first load
        if (!this.ready) {
          for (let i = 0; i < this.N; i++) {
            this.freqNow[i] = this.f0[i];
            this.gainNow[i] = this.g0[i];
            this.phase[i] = 0;
          }
        }

        this.ready = true;
        this.port.postMessage({ type: "ready" });
        return;
      }
    };
  }

  process(inputs, outputs) {
    const out = outputs[0] && outputs[0][0];
    if (!out) return true;

    if (!this.ready) { out.fill(0); return true; }

    const w0 = this.w[0], w1 = this.w[1], w2 = this.w[2];
    const fA = this.freqAlpha;
    const gA = this.gainAlpha;
    const sr = this.sr;
    const twoPi = 2 * Math.PI;

    const wet = this.wet;
    const outGain = this.outGain;

    for (let n = 0; n < out.length; n++) {
      let y = 0;

      for (let i = 0; i < this.N; i++) {
        const fT = w0*this.f0[i] + w1*this.f1[i] + w2*this.f2[i];
        const gT = w0*this.g0[i] + w1*this.g1[i] + w2*this.g2[i];

        const fNow = this.freqNow[i] = fA*this.freqNow[i] + (1 - fA)*fT;
        const gNow = this.gainNow[i] = gA*this.gainNow[i] + (1 - gA)*gT;

        // phase accumulate
        let ph = this.phase[i] + twoPi * (fNow / sr);
        if (ph > twoPi) ph -= twoPi;
        this.phase[i] = ph;

        // y += Math.sin(ph) * gNow;
        // triangle in [-1, 1] from phase in [0, 2π)
        const tri = 2 * Math.abs((ph / Math.PI) - 1) - 1;
        y += tri * gNow;

      }

      y *= (wet * outGain);

      // safety
      if (!Number.isFinite(y)) y = 0;
      if (y > 1) y = 1;
      if (y < -1) y = -1;

      out[n] = y;

      this._meterAcc += y * y;
      this._meterCount += 1;
    }

    if (this._meterCount >= sampleRate / 4) {
      const rms = Math.sqrt(this._meterAcc / this._meterCount);
      this.port.postMessage({ type: "meter", rms });
      this._meterAcc = 0;
      this._meterCount = 0;
    }

    return true;
  }
}

registerProcessor("osc-bank", OscBankProcessor);
