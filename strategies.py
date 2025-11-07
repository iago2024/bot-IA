# strategies.py
import pandas as pd
import ta
import traceback
import numpy as np
from datetime import datetime

# Este arquivo não importa NADA do config.py
# Ele é uma biblioteca "pura" que opera em instâncias de BotManager.

def verificar_filtro_macd_global(df_com_rt, direcao_sinal):
    """
    Função FILTRO: Verifica o MACD global.
    Recebe um DATAFRAME completo.
    Retorna True se o sinal for PERMITIDO, False se for BLOQUEADO.
    """
    try:
        # CORREÇÃO: Acessa a coluna 'close' do DataFrame
        macd = ta.trend.MACD(df_com_rt['close'])
        macd_line = macd.macd().iloc[-1]
        signal_line = macd.macd_signal().iloc[-1]
        hist = macd.macd_diff().iloc[-1]
        hist_prev = macd.macd_diff().iloc[-2]
        hist_2prev = macd.macd_diff().iloc[-3]

        if direcao_sinal == "COMPRA":
            tendencia_alta = (macd_line > signal_line)
            histograma_crescente = (hist > hist_prev) and (hist_prev > hist_2prev)
            if tendencia_alta and histograma_crescente:
                return True # Permitido (MACD confirma alta)
            else:
                return False # Bloqueado

        elif direcao_sinal == "VENDA":
            tendencia_baixa = (macd_line < signal_line)
            histograma_decrescente = (hist < hist_prev) and (hist_prev < hist_2prev)
            if tendencia_baixa and histograma_decrescente:
                return True # Permitido (MACD confirma baixa)
            else:
                return False # Bloqueado
                
        return False
    except Exception:
        return False # Bloqueia em caso de erro

# Assinatura atualizada para aceitar o flag de tempo do bot_manager
def verificar_rsi_reentry_realtime(bot, par, k, df_historico, is_last_10_seconds):
    """
    Verifica RSI usando a config e o estado do 'bot' (BotManager).
    Modifica 'bot.rsi_potencial_sinal' e 'bot.rsi_estado_anterior'.
    O envio do sinal é feito pelo bot_manager na janela 'is_last_10_seconds'.
    """
    config = bot.config
    # CORREÇÃO: Usa .get() para segurança
    rsi_p = config.get('RSI_PERIODO', 14)
    rsi_ls = config.get('RSI_LIMITE_SUPERIOR', 70)
    rsi_li = config.get('RSI_LIMITE_INFERIOR', 30)
    confianca_rsi = config.get('CONFIANCA_RSI', 0.85)
    usar_filtro_macd_rsi = config.get('RSI_USE_MACD_FILTER', True)

    if df_historico is None or len(df_historico) < rsi_p + 3:
        return None

    try:
        preco_atual = float(k['c'])
        preco_abertura = float(k['o'])
        vela_verde = preco_atual > preco_abertura
        vela_vermelha = preco_atual < preco_abertura

        # --- CORREÇÃO: Construir um DATAFRAME completo, não uma Series ---
        df_temp = df_historico.copy()
        ts_atual = pd.to_datetime(k['T'], unit='ms')
        vela_atual_rt_dados = {
            'open': preco_abertura, 'high': float(k['h']), 'low': float(k['l']),
            'close': preco_atual, 'volume': float(k['v'])
        }
        vela_atual_series = pd.DataFrame([vela_atual_rt_dados], index=[ts_atual])
        df_com_rt = pd.concat([df_temp, vela_atual_series])
        # --- FIM DA CORREÇÃO ---

        # CORREÇÃO: Acessa a coluna 'close'
        rsi_series = ta.momentum.RSIIndicator(df_com_rt['close'], window=rsi_p).rsi()
        if len(rsi_series) < 3: return None
        rsi_atual = rsi_series.iloc[-1]
        rsi_anterior_fechada = rsi_series.iloc[-2]

        if usar_filtro_macd_rsi:
            # CORREÇÃO: Acessa a coluna 'close'
            macd = ta.trend.MACD(df_com_rt['close'])
            macd_line = macd.macd().iloc[-1]
            signal_line = macd.macd_signal().iloc[-1]
            hist = macd.macd_diff().iloc[-1]
            macd_line_prev = macd.macd().iloc[-2]
            signal_line_prev = macd.macd_signal().iloc[-2]
            hist_prev = macd.macd_diff().iloc[-2]
            hist_2prev = macd.macd_diff().iloc[-3]

            histograma_crescente = (hist > hist_prev) and (hist_prev > hist_2prev)
            histograma_decrescente = (hist < hist_prev) and (hist_prev < hist_2prev)

        # Usa o lock e o estado DA INSTÂNCIA do bot
        with bot.rsi_lock:
            if par not in bot.rsi_estado_anterior:
                bot.rsi_estado_anterior[par] = {
                    'rsi_anterior_fechada': rsi_anterior_fechada,
                    'timestamp': datetime.now()
                }
            
            rsi_fechada_armazenada = bot.rsi_estado_anterior[par]['rsi_anterior_fechada']

            if rsi_anterior_fechada != rsi_fechada_armazenada:
                bot.rsi_estado_anterior[par]['rsi_anterior_fechada'] = rsi_anterior_fechada
                rsi_fechada_armazenada = rsi_anterior_fechada

            # --- COMPRA ---
            if (rsi_fechada_armazenada < rsi_li and rsi_atual > rsi_li):
                if vela_verde:
                    if usar_filtro_macd_rsi:
                        cruzou_macd = (macd_line_prev < signal_line_prev and macd_line > signal_line)
                        tendencia_alta = (macd_line > signal_line and hist > 0)
                        if (tendencia_alta or cruzou_macd) and histograma_crescente:
                            bot.rsi_potencial_sinal[par] = {
                                'direcao': "COMPRA",
                                'confianca': round(confianca_rsi + 0.06, 2),
                                'motivo': "RSI cruzou sobrevenda + MACD confirmou alta com histograma crescente."
                            }
                        else:
                            bot.rsi_potencial_sinal.pop(par, None)
                    else:
                        bot.rsi_potencial_sinal[par] = {
                            'direcao': "COMPRA",
                            'confianca': confianca_rsi,
                            'motivo': "RSI cruzou sobrevenda (Filtro MACD RSI desligado)."
                        }
            # --- VENDA ---
            elif (rsi_fechada_armazenada > rsi_ls and rsi_atual < rsi_ls):
                if vela_vermelha:
                    if usar_filtro_macd_rsi:
                        cruzou_macd = (macd_line_prev > signal_line_prev and macd_line < signal_line)
                        tendencia_baixa = (macd_line < signal_line and hist < 0)
                        if (tendencia_baixa or cruzou_macd) and histograma_decrescente:
                            bot.rsi_potencial_sinal[par] = {
                                'direcao': "VENDA",
                                'confianca': round(confianca_rsi + 0.06, 2),
                                'motivo': "RSI cruzou sobrecompra + MACD confirmou baixa com histograma decrescente."
                            }
                        else:
                            bot.rsi_potencial_sinal.pop(par, None)
                    else:
                        bot.rsi_potencial_sinal[par] = {
                            'direcao': "VENDA",
                            'confianca': confianca_rsi,
                            'motivo': "RSI cruzou sobrecompra (Filtro MACD RSI desligado)."
                        }
            # Se não entrar em nenhuma condição, limpa o sinal potencial (ex: se a vela reverter)
            else:
                 bot.rsi_potencial_sinal.pop(par, None)
        return None
    except Exception as e:
        print(f"[{bot.username}] Erro em verificar_rsi_reentry_realtime {par}: {e}")
        return None

def verificar_toque_bollinger_realtime(par, k, df_historico, config):
    # CORREÇÃO: Usa .get()
    std_dev_configurado = config.get('BOLLINGER_STD_DEV', 2.7)
    bollinger_periodo = config.get('BOLLINGER_PERIODO', 20)
    offset_percent = config.get('BOLLINGER_OFFSET_PERCENT', 0.0001)
    usar_filtro_macd_global = config.get('USAR_FILTRO_MACD', False)

    if df_historico is None or len(df_historico) < 101:
        return None
    try:
        low_price, high_price = float(k['l']), float(k['h'])
        preco_atual = float(k['c'])
        
        bollinger = ta.volatility.BollingerBands(df_historico['close'], window=bollinger_periodo, window_dev=std_dev_configurado)
        bb_upper = bollinger.bollinger_hband().iloc[-1]
        bb_lower = bollinger.bollinger_lband().iloc[-1]
        ma_100 = ta.trend.sma_indicator(df_historico['close'], window=100).iloc[-1]

        direcao_sinal = None
        if low_price <= (bb_lower * (1 - offset_percent)) and ma_100 < bb_lower:
            direcao_sinal = "COMPRA"
        if high_price >= (bb_upper * (1 + offset_percent)) and ma_100 > bb_upper:
            direcao_sinal = "VENDA"
            
        if direcao_sinal and usar_filtro_macd_global:
            # --- CORREÇÃO: Construir um DATAFRAME completo, não uma Series ---
            df_temp = df_historico.copy()
            ts_atual = pd.to_datetime(k['T'], unit='ms')
            vela_atual_rt_dados = {
                'open': float(k['o']), 'high': high_price, 'low': low_price,
                'close': preco_atual, 'volume': float(k['v'])
            }
            vela_atual_series = pd.DataFrame([vela_atual_rt_dados], index=[ts_atual])
            df_com_rt = pd.concat([df_temp, vela_atual_series])
            # --- FIM DA CORREÇÃO ---
            
            if not verificar_filtro_macd_global(df_com_rt, direcao_sinal):
                return None # Bloqueado pelo MACD

        return direcao_sinal
    except Exception:
        return None

def verificar_sr_realtime(bot, par, k, df_historico):
    config = bot.config
    # CORREÇÃO: Usa .get()
    periodo = config.get('SR_PERIODO', 120)
    toques_necessarios = config.get('SR_TOQUES_NECESSARIOS', 3)
    tolerancia = config.get('SR_TOLERANCIA_PERCENT', 0.0005)
    distancia_min = config.get('SR_DISTANCIA_MIN_TOQUES', 15)
    usar_filtro_macd_global = config.get('USAR_FILTRO_MACD', False)

    if df_historico is None or len(df_historico) < periodo:
        return None

    try:
        df_periodo = df_historico.iloc[-periodo:]
        resistencia_atual = df_periodo['high'].max()
        suporte_atual = df_periodo['low'].min()
        
        preco_high_rt = float(k['h'])
        preco_low_rt = float(k['l'])
        preco_atual = float(k['c'])
        ts_vela_atual = int(k['T']) // 60000 

        direcao_sinal = None

        with bot.sr_lock:
            if par not in bot.sr_niveis:
                bot.sr_niveis[par] = {'res': (resistencia_atual, []), 'sup': (suporte_atual, [])}
                return None
            
            if abs(bot.sr_niveis[par]['res'][0] - resistencia_atual) > (resistencia_atual * tolerancia):
                bot.sr_niveis[par]['res'] = (resistencia_atual, [])
            if abs(bot.sr_niveis[par]['sup'][0] - suporte_atual) > (suporte_atual * tolerancia):
                bot.sr_niveis[par]['sup'] = (suporte_atual, [])

            nivel_res, toques_res = bot.sr_niveis[par]['res']
            zona_res_inferior = nivel_res * (1.0 - tolerancia)
            zona_res_superior = nivel_res * (1.0 + tolerancia)
            
            if zona_res_inferior <= preco_high_rt <= zona_res_superior:
                if not toques_res or (ts_vela_atual - toques_res[-1]) > distancia_min:
                    toques_res.append(ts_vela_atual)
                    if len(toques_res) == toques_necessarios:
                        toques_res.clear()
                        direcao_sinal = "VENDA"

            nivel_sup, toques_sup = bot.sr_niveis[par]['sup']
            zona_sup_inferior = nivel_sup * (1.0 - tolerancia)
            zona_sup_superior = nivel_sup * (1.0 + tolerancia)

            if zona_sup_inferior <= preco_low_rt <= zona_sup_superior:
                if not toques_sup or (ts_vela_atual - toques_sup[-1]) > distancia_min:
                    toques_sup.append(ts_vela_atual)
                    if len(toques_sup) == toques_necessarios:
                        toques_sup.clear()
                        direcao_sinal = "COMPRA"
        
        if direcao_sinal and usar_filtro_macd_global:
            # --- CORREÇÃO: Construir um DATAFRAME completo, não uma Series ---
            df_temp = df_historico.copy()
            ts_atual = pd.to_datetime(k['T'], unit='ms')
            vela_atual_rt_dados = {
                'open': float(k['o']), 'high': preco_high_rt, 'low': preco_low_rt,
                'close': preco_atual, 'volume': float(k['v'])
            }
            vela_atual_series = pd.DataFrame([vela_atual_rt_dados], index=[ts_atual])
            df_com_rt = pd.concat([df_temp, vela_atual_series])
            # --- FIM DA CORREÇÃO ---
            
            if not verificar_filtro_macd_global(df_com_rt, direcao_sinal):
                return None # Bloqueado pelo MACD

        return direcao_sinal
    except Exception as e:
        print(f"[{bot.username}] Erro em verificar_sr_realtime {par}: {e}")
        return None

def verificar_mhi(par, df_historico, config):
    if not config.get('USAR_ESTRATEGIA_MHI', False):
        return None
    try:
        if df_historico is None or len(df_historico) < 5: return None 
        bloco_5m = df_historico.iloc[-5:]
        bullish_candles = (bloco_5m['close'] > bloco_5m['open']).sum()
        bearish_candles = (bloco_5m['close'] < bloco_5m['open']).sum()
        
        direcao_dominante = None
        if bearish_candles >= 3: direcao_dominante = "COMPRA"
        elif bullish_candles >= 3: direcao_dominante = "VENDA"
        else: return None
        
        # CORREÇÃO: Usa .get()
        usar_filtro = config.get('MHI_USE_TREND_FILTER', True)
        trend_periodo = config.get('MHI_TREND_PERIODO', 100)
        usar_filtro_macd_global = config.get('USAR_FILTRO_MACD', False)

        if usar_filtro:
            if len(df_historico) < trend_periodo: return None
            sma_trend = ta.trend.sma_indicator(df_historico['close'], window=trend_periodo).iloc[-1]
            preco_atual = df_historico['close'].iloc[-1]
            if direcao_dominante == "COMPRA" and preco_atual < sma_trend: return None
            if direcao_dominante == "VENDA" and preco_atual > sma_trend: return None
            
        if direcao_dominante and usar_filtro_macd_global:
            # Passa o DataFrame completo
            if not verificar_filtro_macd_global(df_historico, direcao_dominante):
                return None # Bloqueado pelo MACD
        
        return direcao_dominante
    except Exception as e:
        print(f"Erro em verificar_mhi {par}: {e}\n{traceback.format_exc()}")
        return None

def verificar_t5(par, df_historico, config):
    if not config.get('USAR_ESTRATEGIA_T5', False):
        return None
    try:
        if df_historico is None or len(df_historico) < 5: return None

        # CORREÇÃO: Usa .get()
        pavio_min_ratio = config.get('T5_PAVIO_MIN_RATIO', 2.0)
        usar_filtro_macd_global = config.get('USAR_FILTRO_MACD', False)
        
        bloco_5m = df_historico.iloc[-5:]
        vela_43 = bloco_5m.iloc[-2]
        vela_44 = bloco_5m.iloc[-1]
        
        corpo_43 = abs(vela_43['close'] - vela_43['open'])
        sombra_superior_43 = vela_43['high'] - max(vela_43['open'], vela_43['close'])
        sombra_inferior_43 = min(vela_43['open'], vela_43['close']) - vela_43['low']
        
        tem_padrao_43 = False
        direcao_padrao_43 = None
        
        if sombra_inferior_43 >= corpo_43 * pavio_min_ratio and sombra_superior_43 < corpo_43 * 0.5:
            tem_padrao_43 = True; direcao_padrao_43 = "COMPRA"
        elif sombra_superior_43 >= corpo_43 * pavio_min_ratio and sombra_inferior_43 < corpo_43 * 0.5:
            tem_padrao_43 = True; direcao_padrao_43 = "VENDA"
        
        if not tem_padrao_43: return None
        
        vela_43_verde = vela_43['close'] > vela_43['open']
        vela_43_vermelha = vela_43['close'] < vela_43['open']
        vela_44_verde = vela_44['close'] > vela_44['open']
        vela_44_vermelha = vela_44['close'] < vela_44['open']
        
        direcao_t5 = None
        if direcao_padrao_43 == "COMPRA":
            if (vela_43_verde and vela_44_vermelha) or (vela_43_vermelha and vela_44_vermelha):
                direcao_t5 = "COMPRA"
        elif direcao_padrao_43 == "VENDA":
            if (vela_43_verde and vela_44_verde) or (vela_43_vermelha and vela_44_verde):
                direcao_t5 = "VENDA"
                
        if direcao_t5 and usar_filtro_macd_global:
            # Passa o DataFrame completo
            if not verificar_filtro_macd_global(df_historico, direcao_t5):
                return None # Bloqueado pelo MACD
        
        return direcao_t5
    except Exception as e:
        print(f"Erro em verificar_t5 {par}: {e}\n{traceback.format_exc()}")
        return None

# --- ESTRATÉGIA REGIÃO PRINCIPAL (RP) REMOVIDA ---


# --- [NOVA ESTRATÉGIA P3V (Verde-Vermelho-Verde / Vermelho-Verde-Vermelho)] ---

def calcular_vwma(df, periodo=30):
    """ Calcula a Volume Weighted Moving Average (VWMA) """
    cv = df['close'] * df['volume']
    vwma = cv.rolling(window=periodo).sum() / df['volume'].rolling(window=periodo).sum()
    return vwma

# Assinatura atualizada para aceitar os flags de tempo do bot_manager
def verificar_p3v_realtime(bot, par, k, df_historico, is_last_20_seconds, is_last_10_seconds):
    """
    Estratégia P3V: Padrão G-R-G (Compra) ou R-G-R (Venda) com filtro VWMA.
    Modifica 'bot.p3v_potencial_sinal'.
    """
    config = bot.config
    # CORREÇÃO: Usa .get()
    periodo_vwma = config.get("P3V_VWMA_PERIODO", 30) 
    usar_filtro_macd_global = config.get('USAR_FILTRO_MACD', False)
    
    # Precisamos de 3 velas fechadas + a vela atual + dados suficientes para VWMA
    if df_historico is None or len(df_historico) < (periodo_vwma + 3):
        return None

    try:
        # 1. Pegar Velas Fechadas
        vela_1 = df_historico.iloc[-3] # Vela -3
        vela_2 = df_historico.iloc[-2] # Vela -2
        vela_3_fechada = df_historico.iloc[-1] # Vela -1 (que acabou de fechar)
        
        # 2. Pegar Dados da Vela Atual (Realtime)
        preco_open = float(k['o'])
        preco_close = float(k['c'])
        
        # 3. Calcular Cores
        vela_1_verde = vela_1['close'] > vela_1['open']
        vela_1_vermelha = vela_1['close'] < vela_1['open']
        
        vela_2_verde = vela_2['close'] > vela_2['open']
        vela_2_vermelha = vela_2['close'] < vela_2['open']
        
        # A vela 3 (atual) não precisa estar fechada
        vela_3_rt_verde = preco_close > preco_open
        vela_3_rt_vermelha = preco_close < preco_open

        # 4. Calcular VWMA (usando dados fechados + vela atual RT)
        df_temp = df_historico.copy()
        
        ts_atual = pd.to_datetime(k['T'], unit='ms')
        vela_atual_rt_dados = {
            'open': preco_open,
            'high': float(k['h']),
            'low': float(k['l']),
            'close': preco_close,
            'volume': float(k['v'])
        }
        vela_atual_series = pd.DataFrame([vela_atual_rt_dados], index=[ts_atual])
        df_com_rt = pd.concat([df_temp, vela_atual_series])

        # Calcula a VWMA
        vwma_series = calcular_vwma(df_com_rt, periodo=periodo_vwma)
        if vwma_series.isnull().all() or len(vwma_series) < 2:
            return None
        
        vwma_atual = vwma_series.iloc[-1]
        
        # 5. Checar Padrões e Filtros
        direcao_sinal = None
        
        # Padrão de COMPRA: Verde (-3), Vermelha (-2), Verde (RT)
        if vela_1_verde and vela_2_vermelha and vela_3_rt_verde:
            # Filtro: As 3 velas (fechadas -2 e -1, e a RT) devem estar ACIMA da VWMA
            if (vela_1['low'] > vwma_atual and
                vela_2['low'] > vwma_atual and
                preco_open > vwma_atual and # Abertura da vela RT
                preco_close > vwma_atual):  # Fechamento RT
                
                direcao_sinal = "COMPRA"
                
        # Padrão de VENDA: Vermelha (-3), Verde (-2), Vermelha (RT)
        elif vela_1_vermelha and vela_2_verde and vela_3_rt_vermelha:
            # Filtro: As 3 velas (fechadas -2 e -1, e a RT) devem estar ABAIXO da VWMA
            if (vela_1['high'] < vwma_atual and
                vela_2['high'] < vwma_atual and
                preco_open < vwma_atual and # Abertura da vela RT
                preco_close < vwma_atual):  # Fechamento RT
                
                direcao_sinal = "VENDA"
                
        # 6. Checar Filtro MACD Global (se o sinal foi pré-aprovado)
        if direcao_sinal and usar_filtro_macd_global:
            # Passa o DataFrame completo
            if not verificar_filtro_macd_global(df_com_rt, direcao_sinal):
                direcao_sinal = None # Bloqueado pelo MACD

        # 7. Armar o Sinal (para o bot_manager pegar na janela de 20s)
        if direcao_sinal:
            with bot.p3v_lock: 
                if par not in bot.p3v_potencial_sinal:
                    print(f"[{bot.username}] SINAL P3V ARMADO: {direcao_sinal} em {par}")
                bot.p3v_potencial_sinal[par] = { 
                    "direcao": direcao_sinal,
                    "timestamp": datetime.now()
                }
        else:
            # Se o padrão não for atendido (ex: vela RT reverteu), cancela o sinal
            with bot.p3v_lock: 
                bot.p3v_potencial_sinal.pop(par, None) 

    except Exception as e:
        print(f"[{bot.username}] Erro em verificar_p3v_realtime {par}: {e}\n{traceback.format_exc()}")
        with bot.p3v_lock: 
            bot.p3v_potencial_sinal.pop(par, None) 
        return None

# A CHAVE '}' EXTRA QUE CAUSAVA O ERRO DE SINTAXE FOI REMOVIDA.