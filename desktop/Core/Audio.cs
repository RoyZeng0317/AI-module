using System.Buffers.Binary;
using System.Text;
using Silk.NET.OpenAL;
using Silk.NET.OpenAL.Extensions.EXT;

namespace Sinco.Core;

/// <summary>麥克風與喇叭。失敗一律丟出 <see cref="ApiException"/>。</summary>
public interface IAudio
{
    /// <summary>現在的音量，0 到 1：錄音時是麥克風，播放時是喇叭。</summary>
    double Level { get; }

    /// <summary>回傳時已經開始收音。</summary>
    Task Start();

    /// <summary>停止錄音，回傳錄到的聲音。沒有在錄音時回傳空的。</summary>
    Task<Sound> Stop();

    /// <summary>播完才回傳；取消時立刻安靜，不丟例外。</summary>
    Task Play(Sound sound, CancellationToken stop);
}

/// <summary>單聲道或雙聲道的 16-bit PCM。</summary>
public sealed record Sound(short[] Samples, int Rate, int Channels = 1)
{
    public TimeSpan Length => TimeSpan.FromSeconds((double)Samples.Length / Channels / Rate);

    public double Peak => Samples.Length == 0 ? 0 : Samples.Max(s => Math.Abs((double)s)) / 32768;

    /// <summary>某一小段的音量，換算成適合畫動畫的 0 到 1。</summary>
    public static double Loudness(ReadOnlySpan<short> samples)
    {
        if (samples.IsEmpty) return 0;
        double sum = 0;
        foreach (var s in samples) sum += (double)s * s;
        return Math.Min(1, Math.Sqrt(sum / samples.Length) / 32768 * 6);
    }

    public byte[] ToWav()
    {
        var wav = new byte[44 + Samples.Length * 2];
        var at = 0;
        void Text(string s) => at += Encoding.ASCII.GetBytes(s, wav.AsSpan(at));
        void Int(int v) { BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(at), v); at += 4; }
        void Short(int v) { BinaryPrimitives.WriteInt16LittleEndian(wav.AsSpan(at), (short)v); at += 2; }
        Text("RIFF"); Int(wav.Length - 8); Text("WAVEfmt "); Int(16); Short(1); Short(Channels);
        Int(Rate); Int(Rate * Channels * 2); Short(Channels * 2); Short(16); Text("data"); Int(Samples.Length * 2);
        foreach (var s in Samples) Short(s);
        return wav;
    }

    public static Sound FromWav(byte[] wav)
    {
        static ApiException Bad() => new("伺服器傳來的聲音檔看不懂");
        if (wav.Length < 12 || Encoding.ASCII.GetString(wav, 0, 4) != "RIFF" || Encoding.ASCII.GetString(wav, 8, 4) != "WAVE") throw Bad();
        int rate = 0, channels = 0;
        for (long at = 12; at + 8 <= wav.Length;)
        {
            var id = Encoding.ASCII.GetString(wav, (int)at, 4);
            var size = (long)BinaryPrimitives.ReadUInt32LittleEndian(wav.AsSpan((int)at + 4));
            var body = wav.AsSpan((int)at + 8, (int)Math.Min(size, wav.Length - at - 8));
            if (id == "fmt ")
            {
                if (body.Length < 16 || BinaryPrimitives.ReadInt16LittleEndian(body) != 1 || BinaryPrimitives.ReadInt16LittleEndian(body[14..]) != 16) throw Bad();
                channels = BinaryPrimitives.ReadInt16LittleEndian(body[2..]);
                rate = BinaryPrimitives.ReadInt32LittleEndian(body[4..]);
            }
            else if (id == "data")
            {
                if (channels is not (1 or 2) || rate is < 4000 or > 192000) throw Bad();
                var samples = new short[body.Length / 2 / channels * channels];
                for (var i = 0; i < samples.Length; i++) samples[i] = BinaryPrimitives.ReadInt16LittleEndian(body[(i * 2)..]);
                return new(samples, rate, channels);
            }
            at += 8 + size + size % 2;
        }
        throw Bad();
    }
}

/// <summary>用 OpenAL Soft 錄音與播放；Windows、Linux、macOS 共用。每次都重新開預設裝置，中途換耳機也找得到。</summary>
public sealed class OpenAlAudio : IAudio
{
    const int Rate = 16000; // 語音辨識模型用的取樣率
    static readonly TimeSpan Poll = TimeSpan.FromMilliseconds(30);

    static readonly TimeSpan Tail = TimeSpan.FromMilliseconds(120); // 驅動裡還沒送達的聲音，不等的話最後一個字會被切掉

    readonly Lock _gate = new();
    CancellationTokenSource? _recording;
    Task<short[]>? _loop;

    public double Level { get; private set; }

    public unsafe Task Start() => Task.Run(() =>
    {
        lock (_gate)
        {
            if (_loop is not null) return;
            var alc = Library(() => ALContext.GetApi(true));
            if (!alc.TryGetExtension<Capture>(null, out var capture)) throw new ApiException("這台電腦的音效驅動不支援錄音");
            var device = capture.CaptureOpenDevice(null, Rate, BufferFormat.Mono16, Rate * 2);
            if (device is null) throw new ApiException("找不到麥克風，請確認有接上，而且系統設定允許桌面應用程式使用麥克風");
            capture.CaptureStart(device);
            var stop = _recording = new();
            _loop = Task.Factory.StartNew(() => Record(capture, device, stop.Token), TaskCreationOptions.LongRunning);
        }
    });

    unsafe short[] Record(Capture capture, Device* device, CancellationToken stop)
    {
        var all = new List<short>();
        try
        {
            while (true)
            {
                var last = stop.WaitHandle.WaitOne(Poll);
                if (last) Thread.Sleep(Tail);
                var count = capture.GetAvailableSamples(device);
                if (count > 0)
                {
                    var chunk = new short[count];
                    fixed (short* p = chunk) capture.CaptureSamples(device, p, count);
                    all.AddRange(chunk);
                    Level = Sound.Loudness(chunk);
                }
                if (last) return [.. all];
            }
        }
        finally
        {
            Level = 0;
            capture.CaptureStop(device);
            capture.CaptureCloseDevice(device);
        }
    }

    public async Task<Sound> Stop()
    {
        Task<short[]>? loop;
        lock (_gate)
        {
            (loop, _loop) = (_loop, null);
            _recording?.Cancel();
        }
        return new(loop is null ? [] : await loop, Rate);
    }

    public unsafe Task Play(Sound sound, CancellationToken stop) => Task.Factory.StartNew(() =>
    {
        if (sound.Samples.Length == 0) return;
        var alc = Library(() => ALContext.GetApi(true));
        var al = Library(() => AL.GetApi(true));
        var device = alc.OpenDevice(null);
        if (device is null) throw new ApiException("找不到喇叭或耳機，請確認有接上");
        var context = alc.CreateContext(device, null);
        try
        {
            // 每個執行緒只能有一個目前的 context；播放用自己的執行緒，不會互相干擾
            if (context is null || !alc.MakeContextCurrent(context)) throw new ApiException("喇叭打不開，可能正被別的程式獨占");
            var buffer = al.GenBuffer();
            var source = al.GenSource();
            fixed (short* p = sound.Samples)
                al.BufferData(buffer, sound.Channels == 1 ? BufferFormat.Mono16 : BufferFormat.Stereo16, p, sound.Samples.Length * 2, sound.Rate);
            al.SetSourceProperty(source, SourceInteger.Buffer, (int)buffer);
            al.SourcePlay(source);
            var deadline = DateTime.UtcNow + sound.Length + TimeSpan.FromSeconds(3); // 喇叭被拔掉時不會永遠等下去
            var window = sound.Rate * sound.Channels / 25;
            while (!stop.WaitHandle.WaitOne(Poll) && DateTime.UtcNow < deadline)
            {
                al.GetSourceProperty(source, GetSourceInteger.SourceState, out var state);
                if (state != (int)SourceState.Playing) break;
                al.GetSourceProperty(source, GetSourceInteger.SampleOffset, out var offset);
                var from = Math.Min(offset * sound.Channels, sound.Samples.Length);
                Level = Sound.Loudness(sound.Samples.AsSpan(from, Math.Min(window, sound.Samples.Length - from)));
            }
            if (!stop.IsCancellationRequested) Thread.Sleep(Tail);
            al.SourceStop(source);
            al.DeleteSource(source);
            al.DeleteBuffer(buffer);
        }
        finally
        {
            Level = 0;
            alc.MakeContextCurrent(null);
            if (context is not null) alc.DestroyContext(context);
            alc.CloseDevice(device);
        }
    }, TaskCreationOptions.LongRunning);

    static T Library<T>(Func<T> load)
    {
        try
        {
            return load();
        }
        catch (Exception e) when (e is FileNotFoundException or DllNotFoundException or TypeInitializationException)
        {
            throw new ApiException("載入不了音效元件（OpenAL），請重新下載電腦版");
        }
    }
}
