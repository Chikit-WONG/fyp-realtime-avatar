// AudioWorklet：把麦克风采样重采样到 16 kHz，按 80 ms（1280 样本）一帧打包为 Int16 发回主线程。
class PCMWorklet extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = 16000;
    this.frameSamples = (options.processorOptions && options.processorOptions.frameSamples) || 1280;
    this.ratio = sampleRate / this.targetRate; // sampleRate 为全局 AudioContext 采样率
    this.acc = 0; // 重采样相位
    this.out = new Int16Array(this.frameSamples);
    this.outIdx = 0;
    this.last = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // 线性插值降采样
    for (let i = 0; i < ch.length; i++) {
      const cur = ch[i];
      while (this.acc < 1) {
        const s = this.last + (cur - this.last) * this.acc;
        let v = Math.max(-1, Math.min(1, s));
        this.out[this.outIdx++] = v < 0 ? v * 32768 : v * 32767;
        if (this.outIdx >= this.frameSamples) {
          this.port.postMessage(this.out.buffer, [this.out.buffer]);
          this.out = new Int16Array(this.frameSamples);
          this.outIdx = 0;
        }
        this.acc += this.ratio;
      }
      this.acc -= 1;
      this.last = cur;
    }
    return true;
  }
}
registerProcessor('pcm-worklet', PCMWorklet);
