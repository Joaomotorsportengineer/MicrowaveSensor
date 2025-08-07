# =====================
# BIBLIOTECAS
# =====================
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from deap import base, creator, tools, algorithms
from sklearn.linear_model import Ridge
import numpy as np
import pandas as pd
import random
import os
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split


# Cria diretório para salvar os gráficos
os.makedirs('resultados_graficos', exist_ok=True)


# ======================
# ETAPA 1: BASE DE DADOS PARA O MODELO
# ======================

block_size = 2001
freqs = np.linspace(2, 4, block_size)
FREQ_TARGET = 3.2
AMP_TARGET = -37.2
BW_TARGET = 0.07

param_ranges = {
    'a': (7.20, 7.80),
    'g': (0.10, 0.50),
    's': (0.20, 0.50),
    't': (0.20, 0.50),
    'CL': (7.60, 10.60)
}
param_files = {
    'a': 'dados/a.txt',
    'g': 'dados/g.txt',
    's': 'dados/s.txt',
    't': 'dados/t.txt',
    'CL': 'dados/CL.txt'
}


def extrair_dados():
    sensor_base = {
        'a': 7.6,
        'g': 0.3,
        's': 0.3,
        't': 0.3,
        'CL': 7.6
    }
    X, y_freq, y_amp, y_bw = [], [], [], []

    for param, path in param_files.items():
        data = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
        total_blocos = len(data) // block_size
        min_val, max_val = param_ranges[param]

        for i in range(total_blocos):
            bloco = data.iloc[i * block_size:(i + 1) * block_size, 1].values
            freq_min = freqs[np.argmin(bloco)]
            amp_min = np.min(bloco)

            # Cálculo da largura de banda com interpolação cúbica
            limiar = amp_min + 10
            interp_func = interp1d(freqs, bloco, kind='cubic')
            freqs_denso = np.linspace(freqs[0], freqs[-1], 10000)
            s21_denso = interp_func(freqs_denso)
            indices_limiar = np.where(s21_denso <= limiar)[0]
            if len(indices_limiar) == 0:
                largura_banda = 0
            else:
                f_start = freqs_denso[indices_limiar[0]]
                f_end = freqs_denso[indices_limiar[-1]]
                largura_banda = f_end - f_start

            valor_real = min_val + \
                (i / (total_blocos - 1)) * (max_val - min_val)
            entrada = [(valor_real if p == param else sensor_base[p])
                       for p in param_files]

            X.append(entrada)
            y_freq.append(freq_min)
            y_amp.append(amp_min)
            y_bw.append(largura_banda)

    # =====================
    # INTEGRAÇÃO COM DADOS REAIS
    # =====================
    arquivos_reais = {
        "Real_1": {
            "arquivo": "dados/Sensor_Velasquez_Real_1.txt",
            "parametros": {"a": 7.7893, "g": 0.1457, "s": 0.2, "t": 0.2334, "CL": 9.9585}
        },
        "Real_2": {
            "arquivo": "dados/Sensor_Velasquez_Real_2.txt",
            "parametros": {"a": 7.557, "g": 0.1, "s": 0.1, "t": 0.2388, "CL": 10.9529}
        },
        "Real_3": {
            "arquivo": "dados/Sensor_Velasquez_Real_3.txt",
            "parametros": {"a": 7.2, "g": 0.5, "s": 0.2, "t": 0.23, "CL": 8.7972}
        },
        "Real_4": {
            "arquivo": "dados/Sensor_Velasquez_Real_4.txt",
            "parametros": {"a": 7.6550, "g": 0.35, "s": 0.38, "t": 0.42, "CL": 11.33}
        },
        "Real_5": {
            "arquivo": "dados/Sensor_Velasquez_Real_5.txt",
            "parametros": {"a": 7.3550, "g": 0.42, "s": 0.43, "t": 0.37, "CL": 7.9}
        },
        "Real_6": {
            "arquivo": "dados/Sensor_Velasquez_Real_6.txt",
            "parametros": {"a": 7.45, "g": 0.5, "s": 0.2554, "t": 0.46, "CL": 9.123}
        },
        "Real_7": {
            "arquivo": "dados/Sensor_Velasquez_Real_7.txt",
            "parametros": {"a": 7.4256, "g": 0.4105, "s": 0.3304, "t": 0.2, "CL": 11.0464}
        },
        "Real_8": {
            "arquivo": "dados/Sensor_Velasquez_Real_8.txt",
            "parametros": {"a": 7.5272, "g": 0.4566, "s": 0.2288, "t": 0.2005, "CL": 10.4474}
        },
        "Real_9": {
            "arquivo": "dados/Sensor_Velasquez_Real_9.txt",
            "parametros": {"a": 7.7440, "g": 0.3194, "s": 0.2956, "t": 0.2002, "CL": 9.1448}
        },
        "Real_10": {
            "arquivo": "dados/Sensor_Velasquez_Real_10.txt",
            "parametros": {"a": 7.4199, "g": 0.3863, "s": 0.3545, "t": 0.2, "CL": 10.5123}
        },
        "Real_11": {
            "arquivo": "dados/Sensor_Velasquez_Real_11.txt",
            "parametros": {"a": 7.6045, "g": 0.2330, "s": 0.3531, "t": 0.2718, "CL": 10.0776}
        },
        "Real_12": {
            "arquivo": "dados/Sensor_Velasquez_Real_12.txt",
            "parametros": {"a": 7.5591, "g": 0.3773, "s": 0.2868, "t": 0.2906, "CL": 10.8077}
        },
        "Real_13": {
            "arquivo": "dados/Sensor_Velasquez_Real_13.txt",
            "parametros": {"a": 7.6373, "g": 0.2756, "s": 0.2385, "t": 0.3090, "CL": 10.8523}
        },
        "Real_14": {
            "arquivo": "dados/Sensor_Velasquez_Real_14.txt",
            "parametros": {"a": 7.4, "g": 0.2, "s": 0.25, "t": 0.3, "CL": 7.6}
        },
        "Real_15": {
            "arquivo": "dados/Sensor_Velasquez_Real_15.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.2, "t": 0.2, "CL": 8.6}
        },
        "Real_16": {
            "arquivo": "dados/Sensor_Velasquez_Real_16.txt",
            "parametros": {"a": 7.2, "g": 0.5, "s": 0.5, "t": 0.5, "CL": 12.6}
        },
        "Real_17": {
            "arquivo": "dados/Sensor_Velasquez_Real_17.txt",
            "parametros": {"a": 7.7, "g": 0.2, "s": 0.3, "t": 0.5, "CL": 8.1}
        },
        "Real_18": {
            "arquivo": "dados/Sensor_Velasquez_Real_18.txt",
            "parametros": {"a": 7.2, "g": 0.1, "s": 0.2, "t": 0.5, "CL": 12.6}
        },
        "Real_19": {
            "arquivo": "dados/Sensor_Velasquez_Real_19.txt",
            "parametros": {"a": 7.4787, "g": 0.2802, "s": 0.3058, "t": 0.2, "CL": 9.8349}
        },
        "Real_20": {
            "arquivo": "dados/Sensor_Velasquez_Real_20.txt",
            "parametros": {"a": 7.5296, "g": 0.2733, "s": 0.2, "t": 0.2, "CL": 8.4527}
        },
        "Real_21": {
            "arquivo": "dados/Sensor_Velasquez_Real_21.txt",
            "parametros": {"a": 7.6556, "g": 0.3224, "s": 0.2985, "t": 0.2, "CL": 8.7903}
        },
        "Real_22": {
            "arquivo": "dados/Sensor_Velasquez_Real_22.txt",
            "parametros": {"a": 7.3, "g": 0.3, "s": 0.4, "t": 0.4, "CL": 11.6}
        },
        "Real_23": {
            "arquivo": "dados/Sensor_Velasquez_Real_23.txt",
            "parametros": {"a": 7.3, "g": 0.3, "s": 0.4, "t": 0.4, "CL": 9.6}
        },
        "Real_24": {
            "arquivo": "dados/Sensor_Velasquez_Real_24.txt",
            "parametros": {"a": 7.6337, "g": 0.3258, "s": 0.3013, "t": 0.2, "CL": 9.0797}
        },
        "Real_25": {
            "arquivo": "dados/Sensor_Velasquez_Real_25.txt",
            "parametros": {"a": 7.8, "g": 0.4, "s": 0.2, "t": 0.2, "CL": 9.6}
        },
        "Real_26": {
            "arquivo": "dados/Sensor_Velasquez_Real_26.txt",
            "parametros": {"a": 7.8, "g": 0.4, "s": 0.2, "t": 0.2, "CL": 11.6}
        },
        "Real_27": {
            "arquivo": "dados/Sensor_Velasquez_Real_27.txt",
            "parametros": {"a": 7.7293, "g": 0.2863, "s": 0.2, "t": 0.3339, "CL": 8.1562}
        },
        "Real_28": {
            "arquivo": "dados/Sensor_Velasquez_Real_28.txt",
            "parametros": {"a": 7.2, "g": 0.1, "s": 0.2, "t": 0.5, "CL": 12.6}
        },
        "Real_29": {
            "arquivo": "dados/Sensor_Velasquez_Real_29.txt",
            "parametros": {"a": 7.3, "g": 0.3, "s": 0.4, "t": 0.4, "CL": 9.6}
        },
        "Real_30": {
            "arquivo": "dados/Sensor_Velasquez_Real_30.txt",
            "parametros": {"a": 7.6521, "g": 0.3104, "s": 0.2000, "t": 0.3482, "CL": 9.6506}
        },
        "Real_31": {
            "arquivo": "dados/Sensor_Velasquez_Real_31.txt",
            "parametros": {"a": 7.8, "g": 0.1001, "s": 0.3203, "t": 0.2, "CL": 12.6}
        },
        "Real_32": {
            "arquivo": "dados/Sensor_Velasquez_Real_32.txt",
            "parametros": {"a": 7.6787, "g": 0.3183, "s": 0.3029, "t": 0.2, "CL": 8.7451}
        },
        "Real_33": {
            "arquivo": "dados/Sensor_Velasquez_Real_33.txt",
            "parametros": {"a": 7.5069, "g": 0.4926, "s": 0.2426, "t": 0.2212, "CL": 8.2561}
        },
        "Real_34": {
            "arquivo": "dados/Sensor_Velasquez_Real_34.txt",
            "parametros": {"a": 7.6815, "g": 0.1013, "s": 0.3958, "t": 0.3119, "CL": 10.2526}
        },
        "Real_35": {
            "arquivo": "dados/Sensor_Velasquez_Real_35.txt",
            "parametros": {"a": 7.7300, "g": 0.1446, "s": 0.3276, "t": 0.2839, "CL": 12.2888}
        },
        "Real_36": {
            "arquivo": "dados/Sensor_Velasquez_Real_36.txt",
            "parametros": {"a": 7.4714, "g": 0.1, "s": 0.3217, "t": 0.3217, "CL": 11.7535}
        },
        "Real_37": {
            "arquivo": "dados/Sensor_Velasquez_Real_37.txt",
            "parametros": {"a": 7.7024, "g": 0.1742, "s": 0.2947, "t": 0.3301, "CL": 8.3875}
        },
        "Real_38": {
            "arquivo": "dados/Sensor_Velasquez_Real_38.txt",
            "parametros": {"a": 7.7374, "g": 0.2804, "s": 0.3656, "t": 0.2800, "CL": 7.6912}
        },
        "Real_39": {
            "arquivo": "dados/Sensor_Velasquez_Real_39.txt",
            "parametros": {"a": 7.5446, "g": 0.1364, "s": 0.2532, "t": 0.2524, "CL": 7.6132}
        },
        "Real_40": {
            "arquivo": "dados/Sensor_Velasquez_Real_40.txt",
            "parametros": {"a": 7.5771, "g": 0.3749, "s": 0.2863, "t": 0.3283, "CL": 8.3994}
        },
        "Real_41": {
            "arquivo": "dados/Sensor_Velasquez_Real_41.txt",
            "parametros": {"a": 7.8, "g": 0.2751, "s": 0.3044, "t": 0.4013, "CL": 7.6}
        },
        "Real_42": {
            "arquivo": "dados/Sensor_Velasquez_Real_42.txt",
            "parametros": {"a": 7.2009, "g": 0.2835, "s": 0.2986, "t": 0.4134, "CL": 10.9500}
        },
        "Real_43": {
            "arquivo": "dados/Sensor_Velasquez_Real_43.txt",
            "parametros": {"a": 7.3743, "g": 0.3248, "s": 0.3016, "t": 0.4940, "CL": 9.9639}
        },
        "Real_44": {
            "arquivo": "dados/Sensor_Velasquez_Real_44.txt",
            "parametros": {"a": 7.3969, "g": 0.1456, "s": 0.3550, "t": 0.4034, "CL": 10.1041}
        },
        "Real_46": {
            "arquivo": "dados/Sensor_Velasquez_Real_46.txt",
            "parametros": {"a": 7.3957, "g": 0.1258, "s": 0.3084, "t": 0.4600, "CL": 9.4076}
        },
        "Real_47": {
            "arquivo": "dados/Sensor_Velasquez_Real_47.txt",
            "parametros": {"a": 7.4235, "g": 0.3777, "s": 0.3713, "t": 0.3333, "CL": 8.7952}
        },
        "Real_48": {
            "arquivo": "dados/Sensor_Velasquez_Real_48.txt",
            "parametros": {"a": 7.4537, "g": 0.4042, "s": 0.3805, "t": 0.3361, "CL": 8.5426}
        },
        "Real_49": {
            "arquivo": "dados/Sensor_Velasquez_Real_49.txt",
            "parametros": {"a": 7.4788, "g": 0.2000, "s": 0.4077, "t": 0.4088, "CL": 10.2169}
        },
        "Real_50": {
            "arquivo": "dados/Sensor_Velasquez_Real_50.txt",
            "parametros": {"a": 7.3823, "g": 0.2790, "s": 0.2971, "t": 0.3813, "CL": 8.8769}
        },
        "Real_51": {
            "arquivo": "dados/Sensor_Velasquez_Real_51.txt",
            "parametros": {"a": 7.3519, "g": 0.1319, "s": 0.3176, "t": 0.2927, "CL": 9.4775}
        },
        "Real_52": {
            "arquivo": "dados/Sensor_Velasquez_Real_52.txt",
            "parametros": {"a": 7.3519, "g": 0.1319, "s": 0.3176, "t": 0.2927, "CL": 9.4775}
        },
        "Real_53": {
            "arquivo": "dados/Sensor_Velasquez_Real_53.txt",
            "parametros": {"a": 7.4, "g": 0.3, "s": 0.3, "t": 0.5, "CL": 11.2}
        },
        "Real_54": {
            "arquivo": "dados/Sensor_Velasquez_Real_54.txt",
            "parametros": {"a": 7.3, "g": 0.2, "s": 0.5, "t": 0.4, "CL": 10.2}
        },
        "Real_55": {
            "arquivo": "dados/Sensor_Velasquez_Real_55.txt",
            "parametros": {"a": 7.3, "g": 0.5, "s": 0.3, "t": 0.3, "CL": 12.4}
        },
        "Real_56": {
            "arquivo": "dados/Sensor_Velasquez_Real_56.txt",
            "parametros": {"a": 7.7, "g": 0.5, "s": 0.3, "t": 0.4, "CL": 11.5}
        },
        "Real_57": {
            "arquivo": "dados/Sensor_Velasquez_Real_57.txt",
            "parametros": {"a": 7.7, "g": 0.1, "s": 0.2, "t": 0.2, "CL": 9.8}
        },
        "Real_58": {
            "arquivo": "dados/Sensor_Velasquez_Real_58.txt",
            "parametros": {"a": 7.5, "g": 0.4, "s": 0.3, "t": 0.2, "CL": 10.7}
        },
        "Real_59": {
            "arquivo": "dados/Sensor_Velasquez_Real_59.txt",
            "parametros": {"a": 7.4, "g": 0.5, "s": 0.3, "t": 0.4, "CL": 8.5}
        },
        "Real_60": {
            "arquivo": "dados/Sensor_Velasquez_Real_60.txt",
            "parametros": {"a": 7.3, "g": 0.3, "s": 0.4, "t": 0.4, "CL": 10.6}
        },
        "Real_61": {
            "arquivo": "dados/Sensor_Velasquez_Real_61.txt",
            "parametros": {"a": 7.2, "g": 0.5, "s": 0.2, "t": 0.2, "CL": 8.8}
        },
        "Real_62": {
            "arquivo": "dados/Sensor_Velasquez_Real_62.txt",
            "parametros": {"a": 7.3, "g": 0.5, "s": 0.2, "t": 0.2, "CL": 8.6}
        },
        "Real_63": {
            "arquivo": "dados/Sensor_Velasquez_Real_63.txt",
            "parametros": {"a": 7.6, "g": 0.2, "s": 0.2, "t": 0.3, "CL": 7.9}
        },
        "Real_64": {
            "arquivo": "dados/Sensor_Velasquez_Real_64.txt",
            "parametros": {"a": 7.8, "g": 0.1001, "s": 0.2612, "t": 0.3895, "CL": 11.9238}
        },
        "Real_65": {
            "arquivo": "dados/Sensor_Velasquez_Real_65.txt",
            "parametros": {"a": 7.2921, "g": 0.4871, "s": 0.4730, "t": 0.2, "CL": 11.4480}
        },
        "Real_66": {
            "arquivo": "dados/Sensor_Velasquez_Real_66.txt",
            "parametros": {"a": 7.7274, "g": 0.2601, "s": 0.3607, "t": 0.2767, "CL": 9.2064}
        },
        "Real_67": {
            "arquivo": "dados/Sensor_Velasquez_Real_67.txt",
            "parametros": {"a": 7.4086, "g": 0.1, "s": 0.5, "t": 0.2, "CL": 9.8445}
        },
        "Real_68": {
            "arquivo": "dados/Sensor_Velasquez_Real_68.txt",
            "parametros": {"a": 7.5992, "g": 0.1, "s": 0.5, "t": 0.2, "CL": 9.7929}
        },
        "Real_70": {
            "arquivo": "dados/Sensor_Velasquez_Real_70.txt",
            "parametros": {"a": 7.7211, "g": 0.1004, "s": 0.4234, "t": 0.2981, "CL": 11.1752}
        },
        "Real_71": {
            "arquivo": "dados/Sensor_Velasquez_Real_71.txt",
            "parametros": {"a": 7.8, "g": 0.2895, "s": 0.5, "t": 0.2, "CL": 10.9787}
        },
        "Real_72": {
            "arquivo": "dados/Sensor_Velasquez_Real_72.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.4997, "t": 0.2103, "CL": 9.8509}
        },
        "Real_73": {
            "arquivo": "dados/Sensor_Velasquez_Real_73.txt",
            "parametros": {"a": 7.8, "g": 0.1580, "s": 0.2008, "t": 0.3404, "CL": 12.5998}
        },
        "Real_74": {
            "arquivo": "dados/Sensor_Velasquez_Real_74.txt",
            "parametros": {"a": 7.8, "g": 0.1424, "s": 0.2187, "t": 0.4998, "CL": 10.4972}
        },
        "Real_75": {
            "arquivo": "dados/Sensor_Velasquez_Real_75.txt",
            "parametros": {"a": 7.8, "g": 0.1745, "s": 0.22248, "t": 0.3122, "CL": 12.6}
        },
        "Real_76": {
            "arquivo": "dados/Sensor_Velasquez_Real_76.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.5, "t": 0.2, "CL": 10.1}
        },
        "Real_77": {
            "arquivo": "dados/Sensor_Velasquez_Real_77.txt",
            "parametros": {"a": 7.8, "g": 0.2, "s": 0.2, "t": 0.3, "CL": 12.1}
        },
        "Real_78": {
            "arquivo": "dados/Sensor_Velasquez_Real_78.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.5, "t": 0.3, "CL": 11.6}
        },
        "Real_79": {
            "arquivo": "dados/Sensor_Velasquez_Real_79.txt",
            "parametros": {"a": 7.8, "g": 0.2, "s": 0.2, "t": 0.3, "CL": 12.2}
        },
        "Real_80": {
            "arquivo": "dados/Sensor_Velasquez_Real_80.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.5, "t": 0.3, "CL": 11.1}
        },
        "Real_81": {
            "arquivo": "dados/Sensor_Velasquez_Real_81.txt",
            "parametros": {"a": 7.8, "g": 0.3, "s": 0.25, "t": 0.25, "CL": 7.6}
        },
        "Real_82": {
            "arquivo": "dados/Sensor_Velasquez_Real_82.txt",
            "parametros": {"a": 7.8, "g": 0.35, "s": 0.28, "t": 0.28, "CL": 8.6}
        },
        "Real_83": {
            "arquivo": "dados/Sensor_Velasquez_Real_83.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.4, "t": 0.4, "CL": 8.6}
        },
        "Real_84": {
            "arquivo": "dados/Sensor_Velasquez_Real_84.txt",
            "parametros": {"a": 7.8, "g": 0.2, "s": 0.35, "t": 0.35, "CL": 8.4}
        },
        "Real_85": {
            "arquivo": "dados/Sensor_Velasquez_Real_85.txt",
            "parametros": {"a": 7.8, "g": 0.2, "s": 0.3, "t": 0.3, "CL": 9.6}
        },
        "Real_86": {
            "arquivo": "dados/Sensor_Velasquez_Real_86.txt",
            "parametros": {"a": 7.8, "g": 0.2, "s": 0.3, "t": 0.3, "CL": 8.6}
        },
        "Real_87": {
            "arquivo": "dados/Sensor_Velasquez_Real_87.txt",
            "parametros": {"a": 7.8, "g": 0.15, "s": 0.35, "t": 0.35, "CL": 8}
        },
        "Real_88": {
            "arquivo": "dados/Sensor_Velasquez_Real_88.txt",
            "parametros": {"a": 7.8, "g": 0.15, "s": 0.32, "t": 0.32, "CL": 8.45}
        },
        "Real_89": {
            "arquivo": "dados/Sensor_Velasquez_Real_89.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.5, "t": 0.2, "CL": 10.5}
        },
        "Real_90": {
            "arquivo": "dados/Sensor_Velasquez_Real_90.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.5, "t": 0.3, "CL": 11}
        },
        "Real_91": {
            "arquivo": "dados/Sensor_Velasquez_Real_91.txt",
            "parametros": {"a": 7.8, "g": 0.2, "s": 0.5, "t": 0.2, "CL": 10.3}
        },
        "Real_92": {
            "arquivo": "dados/Sensor_Velasquez_Real_92.txt",
            "parametros": {"a": 7.8, "g": 0.1, "s": 0.4, "t": 0.3, "CL": 10.1}
        },
        "Real_93": {
            "arquivo": "dados/Sensor_Velasquez_Real_93.txt",
            "parametros": {"a": 7.8, "g": 0.5, "s": 0.3, "t": 0.3, "CL": 7.6}
        },
        "Real_94": {
            "arquivo": "dados/Sensor_Velasquez_Real_94.txt",
            "parametros": {"a": 7.6, "g": 0.5, "s": 0.5, "t": 0.2, "CL": 11.3}
        },
        "Real_95": {
            "arquivo": "dados/Sensor_Velasquez_Real_95.txt",
            "parametros": {"a": 7.8, "g": 0.5, "s": 0.5, "t": 0.2, "CL": 12.2}
        },
        "Real_96": {
            "arquivo": "dados/Sensor_Velasquez_Real_96.txt",
            "parametros": {"a": 7.7, "g": 0.1, "s": 0.2, "t": 0.4, "CL": 12.5}
        },
        "Real_97": {
            "arquivo": "dados/Sensor_Velasquez_Real_97.txt",
            "parametros": {"a": 7.6, "g": 0.1, "s": 0.2, "t": 0.4, "CL": 12.6}
        },
        "Real_98": {
            "arquivo": "dados/Sensor_Velasquez_Real_98.txt",
            "parametros": {"a": 7.6, "g": 0.5, "s": 0.2, "t": 0.3, "CL": 7.6}
        },
        "Real_99": {
            "arquivo": "dados/Sensor_Velasquez_Real_99.txt",
            "parametros": {"a": 7.6, "g": 0.5, "s": 0.3, "t": 0.3, "CL": 7.6}
        },
        "Real_100": {
            "arquivo": "dados/Sensor_Velasquez_Real_100.txt",
            "parametros": {"a": 7.58, "g": 0.25, "s": 0.41, "t": 0.22, "CL": 7.6}
        },
        "Real_101": {
            "arquivo": "dados/Sensor_Velasquez_Real_101.txt",
            "parametros": {"a": 7.80, "g": 0.24, "s": 0.20, "t": 0.48, "CL": 7.64}
        },
        "Real_102": {
            "arquivo": "dados/Sensor_Velasquez_Real_102.txt",
            "parametros": {"a": 7.54, "g": 0.10, "s": 0.40, "t": 0.20, "CL": 8.12}
        },
        "Real_103": {
            "arquivo": "dados/Sensor_Velasquez_Real_103.txt",
            "parametros": {"a": 7.78, "g": 0.45, "s": 0.24, "t": 0.20, "CL": 12.44}
        },
        "Real_104": {
            "arquivo": "dados/Sensor_Velasquez_Real_104.txt",
            "parametros": {"a": 7.66, "g": 0.5, "s": 0.39, "t": 0.2, "CL": 7.6}
        },
        "Real_105": {
            "arquivo": "dados/Sensor_Velasquez_Real_105.txt",
            "parametros": {"a": 7.30, "g": 0.39, "s": 0.20, "t": 0.20, "CL": 11.26}
        },
        "Real_106": {
            "arquivo": "dados/Sensor_Velasquez_Real_106.txt",
            "parametros": {"a": 7.50, "g": 0.10, "s": 0.50, "t": 0.28, "CL": 11.61}
        },
        "Real_107": {
            "arquivo": "dados/Sensor_Velasquez_Real_107.txt",
            "parametros": {"a": 7.50, "g": 0.10, "s": 0.50, "t": 0.28, "CL": 7.6}
        },
        "Real_108": {
            "arquivo": "dados/Sensor_Velasquez_Real_108.txt",
            "parametros": {"a": 7.2, "g": 0.15, "s": 0.20, "t": 0.20, "CL": 12.44}
        },
        "Real_109": {
            "arquivo": "dados/Sensor_Velasquez_Real_109.txt",
            "parametros": {"a": 7.52, "g": 0.28, "s": 0.28, "t": 0.36, "CL": 8.26}
        },
        "Real_110": {
            "arquivo": "dados/Sensor_Velasquez_Real_110.txt",
            "parametros": {"a": 7.55, "g": 0.38, "s": 0.45, "t": 0.20, "CL": 8.41}
        },
        "Real_111": {
            "arquivo": "dados/Sensor_Velasquez_Real_111.txt",
            "parametros": {"a": 7.57, "g": 0.36, "s": 0.29, "t": 0.29, "CL": 7.60}
        },
        "Real_112": {
            "arquivo": "dados/Sensor_Velasquez_Real_112.txt",
            "parametros": {"a": 7.38, "g": 0.33, "s": 0.28, "t": 0.29, "CL": 7.70}
        },
        "Real_113": {
            "arquivo": "dados/Sensor_Velasquez_Real_113.txt",
            "parametros": {"a": 7.50, "g": 0.20, "s": 0.32, "t": 0.30, "CL": 7.87}
        },
        "Real_114": {
            "arquivo": "dados/Sensor_Velasquez_Real_114.txt",
            "parametros": {"a": 7.70, "g": 0.23, "s": 0.34, "t": 0.32, "CL": 9.20}
        },
        "Real_115": {
            "arquivo": "dados/Sensor_Velasquez_Real_115.txt",
            "parametros": {"a": 7.61, "g": 0.33, "s": 0.25, "t": 0.35, "CL": 7.60}
        },
        "Real_116": {
            "arquivo": "dados/Sensor_Velasquez_Real_116.txt",
            "parametros": {"a": 7.8, "g": 0.33, "s": 0.25, "t": 0.35, "CL": 7.60}
        },
        "Real_117": {
            "arquivo": "dados/Sensor_Velasquez_Real_117.txt",
            "parametros": {"a": 7.53, "g": 0.25, "s": 0.32, "t": 0.30, "CL": 8.36}
        },
        "Real_118": {
            "arquivo": "dados/Sensor_Velasquez_Real_118.txt",
            "parametros": {"a": 7.26, "g": 0.15, "s": 0.30, "t": 0.30, "CL": 7.79}
        },
        "Real_119": {
            "arquivo": "dados/Sensor_Velasquez_Real_119.txt",
            "parametros": {"a": 7.20, "g": 0.35, "s": 0.27, "t": 0.25, "CL": 7.94}
        },
        "Real_120": {
            "arquivo": "dados/Sensor_Velasquez_Real_120.txt",
            "parametros": {"a": 7.58, "g": 0.36, "s": 0.31, "t": 0.28, "CL": 7.60}
        },
        "Real_121": {
            "arquivo": "dados/Sensor_Velasquez_Real_121.txt",
            "parametros": {"a": 7.27, "g": 0.50, "s": 0.25, "t": 0.31, "CL": 7.84}
        },
        "Real_122": {
            "arquivo": "dados/Sensor_Velasquez_Real_122.txt",
            "parametros": {"a": 7.61, "g": 0.32, "s": 0.32, "t": 0.28, "CL": 7.60}
        },
        "Real_123": {
            "arquivo": "dados/Sensor_Velasquez_Real_123.txt",
            "parametros": {"a": 7.70, "g": 0.50, "s": 0.29, "t": 0.30, "CL": 7.60}
        },
        "Real_124": {
            "arquivo": "dados/Sensor_Velasquez_Real_124.txt",
            "parametros": {"a": 7.61, "g": 0.27, "s": 0.30, "t": 0.30, "CL": 7.60}
        },
        "Real_125": {
            "arquivo": "dados/Sensor_Velasquez_Real_125.txt",
            "parametros": {"a": 7.7, "g": 0.32, "s": 0.31, "t": 0.33, "CL": 8.53}
        },
        "Real_126": {
            "arquivo": "dados/Sensor_Velasquez_Real_126.txt",
            "parametros": {"a": 7.29, "g": 0.40, "s": 0.25, "t": 0.30, "CL": 7.91}
        },
        "Real_127": {
            "arquivo": "dados/Sensor_Velasquez_Real_127.txt",
            "parametros": {"a": 7.37, "g": 0.15, "s": 0.28, "t": 0.38, "CL": 8.46}
        },
        "Real_128": {
            "arquivo": "dados/Sensor_Velasquez_Real_128.txt",
            "parametros": {"a": 7.53, "g": 0.30, "s": 0.30, "t": 0.29, "CL": 7.62}
        },
        "Real_129": {
            "arquivo": "dados/Sensor_Velasquez_Real_129.txt",
            "parametros": {"a": 7.57, "g": 0.31, "s": 0.36, "t": 0.26, "CL": 8.33}
        },
        "Real_130": {
            "arquivo": "dados/Sensor_Velasquez_Real_130.txt",
            "parametros": {"a": 7.51, "g": 0.36, "s": 0.34, "t": 0.29, "CL": 8.76}
        },
        "Real_131": {
            "arquivo": "dados/Sensor_Velasquez_Real_131.txt",
            "parametros": {"a": 7.53, "g": 0.20, "s": 0.26, "t": 0.34, "CL": 7.6}
        },
        "Real_132": {
            "arquivo": "dados/Sensor_Velasquez_Real_132.txt",
            "parametros": {"a": 7.20, "g": 0.15, "s": 0.25, "t": 0.37, "CL": 7.87}
        },
        "Real_133": {
            "arquivo": "dados/Sensor_Velasquez_Real_133.txt",
            "parametros": {"a": 7.20, "g": 0.40, "s": 0.50, "t": 0.25, "CL": 9.41}
        },
        "Real_134": {
            "arquivo": "dados/Sensor_Velasquez_Real_134.txt",
            "parametros": {"a": 7.30, "g": 0.28, "s": 0.40, "t": 0.25, "CL": 9.6}
        },
        "Real_135": {
            "arquivo": "dados/Sensor_Velasquez_Real_135.txt",
            "parametros": {"a": 7.61, "g": 0.28, "s": 0.35, "t": 0.27, "CL": 8.02}
        },
        "Real_136": {
            "arquivo": "dados/Sensor_Velasquez_Real_136.txt",
            "parametros": {"a": 7.34, "g": 0.24, "s": 0.48, "t": 0.26, "CL": 8.76}
        },
        "Real_137": {
            "arquivo": "dados/Sensor_Velasquez_Real_137.txt",
            "parametros": {"a": 7.20, "g": 0.15, "s": 0.44, "t": 0.35, "CL": 9.30}
        },
        "Real_138": {
            "arquivo": "dados/Sensor_Velasquez_Real_138.txt",
            "parametros": {"a": 7.21, "g": 0.19, "s": 0.36, "t": 0.28, "CL": 8.19}
        },
        "Real_139": {
            "arquivo": "dados/Sensor_Velasquez_Real_139.txt",
            "parametros": {"a": 7.22, "g": 0.21, "s": 0.42, "t": 0.28, "CL": 9.01}
        },
        "Real_140": {
            "arquivo": "dados/Sensor_Velasquez_Real_140.txt",
            "parametros": {"a": 7.20, "g": 0.21, "s": 0.41, "t": 0.27, "CL": 8.52}
        },
        "Real_141": {
            "arquivo": "dados/Sensor_Velasquez_Real_141.txt",
            "parametros": {"a": 7.20, "g": 0.20, "s": 0.38, "t": 0.28, "CL": 8.38}
        },
        "Real_142": {
            "arquivo": "dados/Sensor_Velasquez_Real_142.txt",
            "parametros": {"a": 7.20, "g": 0.20, "s": 0.38, "t": 0.28, "CL": 8.38}
        },
        "Real_143": {
            "arquivo": "dados/Sensor_Velasquez_Real_143.txt",
            "parametros": {"a": 7.69, "g": 0.46, "s": 0.50, "t": 0.31, "CL": 12.6}
        },
        "Real_144": {
            "arquivo": "dados/Sensor_Velasquez_Real_144.txt",
            "parametros": {"a": 7.20, "g": 0.50, "s": 0.50, "t": 0.44, "CL": 11.94}
        },
        "Real_145": {
            "arquivo": "dados/Sensor_Velasquez_Real_145.txt",
            "parametros": {"a": 7.49, "g": 0.30, "s": 0.32, "t": 0.30, "CL": 8.58}
        },
        "Real_146": {
            "arquivo": "dados/Sensor_Velasquez_Real_146.txt",
            "parametros": {"a": 7.63, "g": 0.38, "s": 0.36, "t": 0.29, "CL": 9.08}
        },
        "Real_147": {
            "arquivo": "dados/Sensor_Velasquez_Real_147.txt",
            "parametros": {"a": 7.46, "g": 0.32, "s": 0.30, "t": 0.27, "CL": 7.98}
        },
        "Real_148": {
            "arquivo": "dados/Sensor_Velasquez_Real_148.txt",
            "parametros": {"a": 7.57, "g": 0.11, "s": 0.29, "t": 0.30, "CL": 7.65}
        },
        "Real_149": {
            "arquivo": "dados/Sensor_Velasquez_Real_149.txt",
            "parametros": {"a": 7.71, "g": 0.42, "s": 0.28, "t": 0.32, "CL": 7.85}
        },
        "Real_150": {
            "arquivo": "dados/Sensor_Velasquez_Real_150.txt",
            "parametros": {"a": 7.59, "g": 0.32, "s": 0.33, "t": 0.27, "CL": 8.07}
        },
        "Real_151": {
            "arquivo": "dados/Sensor_Velasquez_Real_151.txt",
            "parametros": {"a": 7.79, "g": 0.29, "s": 0.30, "t": 0.43, "CL": 9.91}
        },
        "Real_152": {
            "arquivo": "dados/Sensor_Velasquez_Real_152.txt",
            "parametros": {"a": 7.57, "g": 0.19, "s": 0.30, "t": 0.29, "CL": 7.62}
        },
        "Real_153": {
            "arquivo": "dados/Sensor_Velasquez_Real_153.txt",
            "parametros": {"a": 7.20, "g": 0.50, "s": 0.22, "t": 0.33, "CL": 7.60}
        },
        "Real_154": {
            "arquivo": "dados/Sensor_Velasquez_Real_154.txt",
            "parametros": {"a": 7.69, "g": 0.15, "s": 0.46, "t": 0.25, "CL": 9.86}
        },
        "Real_155": {
            "arquivo": "dados/Sensor_Velasquez_Real_155.txt",
            "parametros": {"a": 7.46, "g": 0.30, "s": 0.33, "t": 0.29, "CL": 8.71}
        },
        "Real_156": {
            "arquivo": "dados/Sensor_Velasquez_Real_156.txt",
            "parametros": {"a": 7.72, "g": 0.42, "s": 0.28, "t": 0.31, "CL": 7.60}
        },
        "Real_157": {
            "arquivo": "dados/Sensor_Velasquez_Real_157.txt",
            "parametros": {"a": 7.45, "g": 0.25, "s": 0.41, "t": 0.28, "CL": 9.53}
        },
        "Real_158": {
            "arquivo": "dados/Sensor_Velasquez_Real_158.txt",
            "parametros": {"a": 7.20, "g": 0.50, "s": 0.36, "t": 0.27, "CL": 9.26}
        },
        "Real_159": {
            "arquivo": "dados/Sensor_Velasquez_Real_159.txt",
            "parametros": {"a": 7.76, "g": 0.50, "s": 0.39, "t": 0.27, "CL": 9.46}
        },
        "Real_160": {
            "arquivo": "dados/Sensor_Velasquez_Real_160.txt",
            "parametros": {"a": 7.51, "g": 0.46, "s": 0.32, "t": 0.38, "CL": 10.60}
        },
        "Real_161": {
            "arquivo": "dados/Sensor_Velasquez_Real_161.txt",
            "parametros": {"a": 7.46, "g": 0.49, "s": 0.33, "t": 0.36, "CL": 10.58}
        },
        "Real_162": {
            "arquivo": "dados/Sensor_Velasquez_Real_162.txt",
            "parametros": {"a": 7.41, "g": 0.30, "s": 0.48, "t": 0.26, "CL": 10.60}
        },
        "Real_163": {
            "arquivo": "dados/Sensor_Velasquez_Real_163.txt",
            "parametros": {"a": 7.55, "g": 0.50, "s": 0.33, "t": 0.31, "CL": 9.90}
        },
        "Real_164": {
            "arquivo": "dados/Sensor_Velasquez_Real_164.txt",
            "parametros": {"a": 7.79, "g": 0.29, "s": 0.27, "t": 0.50, "CL": 10.58}
        },
        "Real_165": {
            "arquivo": "dados/Sensor_Velasquez_Real_165.txt",
            "parametros": {"a": 7.46, "g": 0.27, "s": 0.26, "t": 0.31, "CL": 7.6}
        },
        "Real_166": {
            "arquivo": "dados/Sensor_Velasquez_Real_166.txt",
            "parametros": {"a": 7.47, "g": 0.27, "s": 0.50, "t": 0.21, "CL": 9.91}
        },
        "Real_167": {
            "arquivo": "dados/Sensor_Velasquez_Real_167.txt",
            "parametros": {"a": 7.80, "g": 0.50, "s": 0.23, "t": 0.50, "CL": 8.92}
        },
        "Real_168": {
            "arquivo": "dados/Sensor_Velasquez_Real_168.txt",
            "parametros": {"a": 7.47, "g": 0.39, "s": 0.41, "t": 0.28, "CL": 9.92}
        },
        "Real_169": {
            "arquivo": "dados/Sensor_Velasquez_Real_169.txt",
            "parametros": {"a": 7.32, "g": 0.43, "s": 0.23, "t": 0.31, "CL": 7.60}
        },
        "Real_170": {
            "arquivo": "dados/Sensor_Velasquez_Real_170.txt",
            "parametros": {"a": 7.32, "g": 0.34, "s": 0.50, "t": 0.20, "CL": 10.27}
        },
        "Real_171": {
            "arquivo": "dados/Sensor_Velasquez_Real_171.txt",
            "parametros": {"a": 7.60, "g": 0.38, "s": 0.35, "t": 0.37, "CL": 10.60}
        },
        "Real_172": {
            "arquivo": "dados/Sensor_Velasquez_Real_172.txt",
            "parametros": {"a": 7.21, "g": 0.11, "s": 0.50, "t": 0.30, "CL": 10.58}
        },
        "Real_173": {
            "arquivo": "dados/Sensor_Velasquez_Real_173.txt",
            "parametros": {"a": 7.20, "g": 0.10, "s": 0.25, "t": 0.40, "CL": 7.60}
        },
        "Real_174": {
            "arquivo": "dados/Sensor_Velasquez_Real_174.txt",
            "parametros": {"a": 7.39, "g": 0.24, "s": 0.50, "t": 0.26, "CL": 10.59}
        },
        "Real_175": {
            "arquivo": "dados/Sensor_Velasquez_Real_175.txt",
            "parametros": {"a": 7.56, "g": 0.18, "s": 0.32, "t": 0.27, "CL": 7.62}
        },
        "Real_176": {
            "arquivo": "dados/Sensor_Velasquez_Real_176.txt",
            "parametros": {"a": 7.80, "g": 0.50, "s": 0.28, "t": 0.44, "CL": 9.39}
        }





    }

    X_reais, y_freq_reais, y_amp_reais, y_bw_reais = [], [], [], []
    for nome, info in arquivos_reais.items():
        df = pd.read_csv(info["arquivo"], sep=r"\s+",
                         header=None, names=["f", "S21_dB"])
        freq_min = df["f"][np.argmin(df["S21_dB"])]
        amp_min = df["S21_dB"].min()
        limiar = amp_min + 5
        interp_func = interp1d(df["f"], df["S21_dB"], kind='cubic')
        freqs_denso = np.linspace(df["f"].min(), df["f"].max(), 10000)
        s21_denso = interp_func(freqs_denso)
        indices_limiar = np.where(s21_denso <= limiar)[0]
        if len(indices_limiar) == 0:
            largura_banda = 0
        else:
            f_start = freqs_denso[indices_limiar[0]]
            f_end = freqs_denso[indices_limiar[-1]]
            largura_banda = f_end - f_start
        entrada = [info["parametros"][p] for p in param_files]
        X_reais.append(entrada)
        y_freq_reais.append(freq_min)
        y_amp_reais.append(amp_min)
        y_bw_reais.append(largura_banda)

    # Combina os dados simulados e reais
    X_total = np.vstack([X, X_reais])
    y_freq_total = np.concatenate([y_freq, y_freq_reais])
    y_amp_total = np.concatenate([y_amp, y_amp_reais])
    y_bw_total = np.concatenate([y_bw, y_bw_reais])

    return np.array(X_total), np.array(y_freq_total), np.array(y_amp_total), np.array(y_bw_total)


X_total, y_freq_total, y_amp_total, y_bw_total = extrair_dados()

# =====================
# ETAPA 2: TREINAMENTO DO MODELO MLP
# =====================

# Pré-processamento: normalização dos dados
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_total)

# Unifica as saídas como um problema de regressão multivariada
Y = np.stack([y_freq_total, y_amp_total, y_bw_total], axis=1)
scaler_Y = StandardScaler()
Y_scaled = scaler_Y.fit_transform(Y)

# Divisão dos dados em treino e teste
X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, Y_scaled, test_size=0.2, random_state=42)

# Criação do modelo MLP
mlp = MLPRegressor(
    hidden_layer_sizes=(120, 70, 50),  # arquitetura com 3 camadas ocultas
    activation='relu',
    solver='adam',
    max_iter=10000,
    random_state=42
)

# Treinamento
mlp.fit(X_train, Y_train)

# Predição e avaliação
Y_pred_scaled = mlp.predict(X_test)
Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
Y_test_original = scaler_Y.inverse_transform(Y_test)

# Avaliação com erro médio absoluto por saída

mae_freq = mean_absolute_error(Y_test_original[:, 0], Y_pred[:, 0])
mae_amp = mean_absolute_error(Y_test_original[:, 1], Y_pred[:, 1])
mae_bw = mean_absolute_error(Y_test_original[:, 2], Y_pred[:, 2])

# Coeficiente de determinação (R²)
r2_freq = r2_score(Y_test_original[:, 0], Y_pred[:, 0])
r2_amp = r2_score(Y_test_original[:, 1], Y_pred[:, 1])
r2_bw = r2_score(Y_test_original[:, 2], Y_pred[:, 2])

# Exemplo de nova entrada
# formato: [[a, g, s, t, CL]]
entrada_nova = np.array([[7.6, 0.3, 0.3, 0.3, 7.6]])
entrada_nova_scaled = scaler_X.transform(entrada_nova)
saida_prevista_scaled = mlp.predict(entrada_nova_scaled)
saida_prevista = scaler_Y.inverse_transform(saida_prevista_scaled)

print(f"Frequência prevista: {saida_prevista[0, 0]:.4f} GHz")
print(f"Amplitude prevista: {saida_prevista[0, 1]:.2f} dB")
print(f"Largura de banda prevista: {saida_prevista[0, 2]:.4f} GHz")

# =====================
# ETAPA 3: OTIMIZAÇÃO COM AG
# =====================

# Função de clipping (limita valores ao intervalo permitido)


def clip_individual(ind):
    for i, key in enumerate(param_ranges):
        min_val, max_val = param_ranges[key]
        ind[i] = min(max(ind[i], min_val), max_val)
    return ind

# Função objetivo com base no modelo treinado


def avaliar_individuo(ind):
    entrada = np.array(ind).reshape(1, -1)
    entrada_scaled = scaler_X.transform(entrada)
    saida_scaled = mlp.predict(entrada_scaled)
    saida = scaler_Y.inverse_transform(saida_scaled)[0]

    freq, amp, bw = saida

    # Erros absolutos
    erro_freq = abs(freq - FREQ_TARGET)
    erro_amp = abs(amp - AMP_TARGET)
    erro_bw = abs(bw - BW_TARGET)

    # Soma ponderada dos erros
    custo_total = 100 * erro_freq + 5 * erro_amp + 500 * erro_bw
    return (custo_total,)  # precisa ser tupla


# Criador do problema
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

# Função para gerar indivíduos dentro dos limites


def criar_individuo():
    return creator.Individual([
        random.uniform(*param_ranges['a']),
        random.uniform(*param_ranges['g']),
        random.uniform(*param_ranges['s']),
        random.uniform(*param_ranges['t']),
        random.uniform(*param_ranges['CL']),
    ])

# Operadores com correção (clipping)


def crossover_com_limite(ind1, ind2):
    tools.cxBlend(ind1, ind2, alpha=0.5)
    return clip_individual(ind1), clip_individual(ind2)


def mutacao_com_limite(ind):
    tools.mutGaussian(ind, mu=0, sigma=0.1, indpb=0.2)
    return clip_individual(ind),


# Registro no toolbox
toolbox = base.Toolbox()
toolbox.register("individual", criar_individuo)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", avaliar_individuo)
toolbox.register("mate", crossover_com_limite)
toolbox.register("mutate", mutacao_com_limite)
toolbox.register("select", tools.selTournament, tournsize=3)

# Execução do algoritmo
pop = toolbox.population(n=500)
NGEN = 1000
hof = tools.HallOfFame(1)

algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.4,
                    ngen=NGEN, halloffame=hof, verbose=True)

# Resultado final com arredondamento e verificação de faixa
melhor_individuo = hof[0]
melhor_individuo = [round(max(min(val, param_ranges[key][1]), param_ranges[key][0]), 2)
                    for val, key in zip(melhor_individuo, param_ranges)]

entrada_final = np.array(melhor_individuo).reshape(1, -1)
entrada_final_scaled = scaler_X.transform(entrada_final)
saida_final_scaled = mlp.predict(entrada_final_scaled)
saida_final = scaler_Y.inverse_transform(saida_final_scaled)[0]

# Impressão formatada
print("\n=== RESULTADO OTIMIZADO ===")
print("Parâmetros ótimos:")
print(f" a  = {melhor_individuo[0]:.2f}")
print(f" g  = {melhor_individuo[1]:.2f}")
print(f" s  = {melhor_individuo[2]:.2f}")
print(f" t  = {melhor_individuo[3]:.2f}")
print(f"CL  = {melhor_individuo[4]:.2f}")

print("\nSaídas previstas:")
print(f" Freq mínima       = {saida_final[0]:.3f} GHz")
print(f" Amplitude mínima  = {saida_final[1]:.2f} dB")
print(f" Largura de banda  = {saida_final[2]:.3f} GHz")

print("\n=== Avaliação do MLP ===")
print(f"Frequência - MAE: {mae_freq:.5f} GHz | R²: {r2_freq:.4f}")
print(f"Amplitude  - MAE: {mae_amp:.5f} dB  | R²: {r2_amp:.4f}")
print(f"Largura BW - MAE: {mae_bw:.5f} GHz | R²: {r2_bw:.4f}")
