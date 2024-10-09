import soundfile as sf
data, s = sf.read('data/audio_regression/vctk_p335_023_mic1.flac')

sf.write("data/audio_regression/vctk_p335_023_mic1.wav", data, s)