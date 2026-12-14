import spikeinterface.preprocessing as spre
import spikeinterface.extractors as se


class pre_data():

    def __init__(self, input_path, channel_num, data_dtype, sampling_rate):

        self.input_path = input_path
        self.sampling_rate = sampling_rate
        self.num_channels = int(channel_num)
        self.dtype = data_dtype

        self.recording = se.read_binary(self.input_path,
                                         sampling_frequency=self.sampling_rate,
                                         num_channels=self.num_channels,
                                         dtype=self.dtype)
   
    def filter_wave(self):
        
        # 带通滤波：freq_max 不能超过 Nyquist (fs/2)，否则 scipy 会抛
        # "Digital filter critical frequencies must be 0 < Wn < fs/2"。
        # 3Brain 采样率较低(10443Hz, fs/2≈5221.5)，固定 6000 会越界，故自适应钳制。
        fs = float(self.recording.get_sampling_frequency())
        nyquist = fs / 2.0
        freq_max = min(6000.0, nyquist * 0.95)   # 上限保留 5% 裕量
        freq_min = min(300.0, freq_max * 0.5)     # 下限低于上限即可
        self.recording_f = spre.bandpass_filter(self.recording, freq_min=freq_min, freq_max=freq_max)
        
        # 设置基准参考线
        self.recording_cmr = spre.common_reference(self.recording_f, reference="global", operator="median")

        
        
    def show_predata(self):
        
        ##展示预处理后的数据
        self.rec_dict = dict(raw_data=self.recording, band_pass=self.recording_f, pre_process = self.recording_cmr)

        return self.rec_dict
    
    
    def RUN_PREPROCESSING_DATA(self):
        self.filter_wave()
        self.rec_dict = self.show_predata()
        return self.rec_dict
        
