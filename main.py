# ==============================================================================
# 東証全銘柄 Stage 2 トレンドテンプレート & RSリーダー株スクリーナー
# 【理想のエントリー帯（新高値ブレイク＆50日線押し目）・利確目標完全可視化】
# ==============================================================================
import os
import sys
import subprocess
import urllib.request
import time
import warnings
warnings.filterwarnings('ignore')

# 必要なパッケージのインストール
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "yfinance", "scipy", "pandas", "numpy", "xlrd", "mplfinance", "matplotlib", "requests", "japanize-matplotlib"], check=True)

import pandas as pd
import numpy as np
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib.pyplot as plt
import mplfinance as mpf
import matplotlib.gridspec as gridspec
import japanize_matplotlib
import requests

DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()

# 1. JPX公式から東証全銘柄を取得
jpx_url = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
jpx_file = "data_j.xls"
stock_dict = {}

try:
    req = urllib.request.Request(jpx_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response, open(jpx_file, 'wb') as out_file:
        out_file.write(response.read())
    
    df_jpx = pd.read_excel(jpx_file)
    target_markets = ['プライム（内国株式）', 'スタンダード（内国株式）', 'グロース（内国株式）']
    target_df = df_jpx[df_jpx['市場・商品区分'].isin(target_markets)].copy()
    
    for _, row in target_df.iterrows():
        code_str = str(row['コード']).strip()
        if len(code_str) == 4 and code_str.isdigit():
            stock_dict[code_str] = {
                "name": str(row['銘柄名']),
                "market": str(row['市場・商品区分']).replace('（内国株式）', '')
            }
    tickers = list(stock_dict.keys())
except Exception:
    tickers = ["7203", "6758", "8035", "9984", "4526", "2120"]

# 2. Stage 2 スコアリング関数
def calculate_stage2_score(rs_raw, ma200_slope_pct, high52_dist_pct, vol_ratio):
    # RSモメンタムスコア（配点 35）
    if rs_raw >= 40.0: score_rs = 35
    elif rs_raw >= 25.0: score_rs = 28
    elif rs_raw >= 15.0: score_rs = 20
    else: score_rs = 10
    
    # 200SMAの傾き（配点 25）
    if ma200_slope_pct >= 4.0: score_slope = 25
    elif ma200_slope_pct >= 2.0: score_slope = 20
    elif ma200_slope_pct >= 0.5: score_slope = 14
    else: score_slope = 6
    
    # 52週高値近接度（配点 20）
    if high52_dist_pct <= 5.0: score_high = 20
    elif high52_dist_pct <= 10.0: score_high = 16
    elif high52_dist_pct <= 18.0: score_high = 12
    else: score_high = 6
    
    # 出来高支持（配点 20）
    if vol_ratio >= 1.5: score_vol = 20
    elif vol_ratio >= 1.1: score_vol = 15
    elif vol_ratio >= 0.9: score_vol = 10
    else: score_vol = 5
    
    return min(100, max(0, score_rs + score_slope + score_high + score_vol))

# 3. Stage 2 トレンドテンプレート判定ロジック
def analyze_stage2(code):
    try:
        ticker = yf.Ticker(f"{code}.T")
        df = ticker.history(period="2y", interval="1d", timeout=10)
        if df.empty or len(df) < 250:
            return None
        
        close = df['Close'].values
        high = df['High'].values
        low = df['Low'].values
        volume = df['Volume'].values
        
        current_close = close[-1]
        current_vol = int(volume[-1])
        ma20_vol = np.mean(volume[-20:])
        ma50_vol = int(np.mean(volume[-50:])) if len(volume) >= 50 else int(np.mean(volume))
        
        if current_close < 250 or ma20_vol < 30000:
            return None
        
        sma50 = pd.Series(close).rolling(50).mean().values
        sma150 = pd.Series(close).rolling(150).mean().values
        sma200 = pd.Series(close).rolling(200).mean().values
        
        # Stage 2 必須条件
        if not (current_close > sma150[-1] and current_close > sma200[-1]):
            return None
        if not (sma150[-1] > sma200[-1]):
            return None
        
        ma200_slope = (sma200[-1] - sma200[-20]) / sma200[-20]
        if ma200_slope <= 0.001:
            return None
        ma200_slope_pct = round(ma200_slope * 100, 2)
        
        if not (sma50[-1] > sma150[-1] and sma50[-1] > sma200[-1]):
            return None
        if not (current_close >= sma50[-1] * 0.96):
            return None
        
        low52 = np.min(low[-250:])
        up_from_low52 = (current_close - low52) / low52
        if up_from_low52 < 0.25:
            return None
        
        high52 = np.max(high[-250:])
        dist_from_high52 = (high52 - current_close) / high52
        if dist_from_high52 > 0.22:
            return None
        high52_dist_pct = round(dist_from_high52 * 100, 1)
        
        rs_raw = ((close[-1] - close[-120]) / close[-120]) * 100
        if rs_raw < 10.0:
            return None
        
        vol_ratio = current_vol / max(1, ma50_vol)
        score = calculate_stage2_score(rs_raw, ma200_slope_pct, high52_dist_pct, vol_ratio)
        
        trading_value_mil = round((current_close * current_vol) / 1_000_000, 1)
        
        # ① 理想のブレイク買い帯（52週高値 〜 +3.0%）
        break_buy_min = round(high52, 1)
        break_buy_max = round(high52 * 1.03, 1)
        
        # ② 理想の押し目買い帯（50日線 〜 +3.0%）
        pullback_buy_min = round(sma50[-1], 1)
        pullback_buy_max = round(sma50[-1] * 1.03, 1)
        
        # 立ち位置の判定アクション
        dist_from_sma50_pct = ((current_close - sma50[-1]) / sma50[-1]) * 100
        if dist_from_high52 <= 0.035:
            action_status = "【新高値ブレイク狙い】高値上抜けで即エントリー可"
        elif dist_from_sma50_pct <= 4.0:
            action_status = "【50日線押し目圏】サポート反発で押し目買い可"
        else:
            action_status = "【保ち合い中】高値ブレイクか50日線接近を待つ"
        
        # 防衛ライン（50日線 -3% 割れ）
        stop_loss = round(sma50[-1] * 0.97, 1)
        risk_pct = round(((current_close - stop_loss) / current_close) * 100, 1)
        
        # 大相場目標
        target_tp1 = round(current_close * 1.30, 1) # 中期目標: +30%
        target_tp2 = round(current_close * 1.60, 1) # 大相場目標: +60%
        rr_ratio_tp1 = round(30.0 / max(0.1, risk_pct), 2)
        rr_ratio_tp2 = round(60.0 / max(0.1, risk_pct), 2)
        
        info = stock_dict.get(code, {"name": code, "market": "-"})
        plot_start = max(0, len(df) - 180)
        
        return {
            "スコア": score,
            "コード": code,
            "市場": info["market"],
            "銘柄名": info["name"],
            "現在値": round(current_close, 1),
            "52週高値": round(high52, 1),
            "52週高値まで": f"-{high52_dist_pct}%",
            "52週安値から": f"+{up_from_low52 * 100:.1f}%",
            "半年リターン": f"+{rs_raw:.1f}%",
            "200日線傾き": f"+{ma200_slope_pct}%",
            "ブレイク買い帯": f"{break_buy_min} 〜 {break_buy_max} 円",
            "押し目買い帯": f"{pullback_buy_min} 〜 {pullback_buy_max} 円",
            "推奨アクション": action_status,
            "中期目標(+30%)": f"{target_tp1}円",
            "大相場目標(+60%)": f"{target_tp2}円",
            "防衛ライン": f"{stop_loss}円 (-{risk_pct}%)",
            "RR比": f"1:{rr_ratio_tp1} (中期) / 1:{rr_ratio_tp2} (大相場)",
            "出来高急増比": f"{vol_ratio:.2f}倍",
            "当日出来高_fmt": f"{current_vol:,} 株",
            "売買代金": f"{trading_value_mil:,.1f} 百万円",
            "df": df.iloc[plot_start:],
            "high52": high52,
            "target_tp1": target_tp1,
            "target_tp2": target_tp2,
            "stop_loss": stop_loss
        }
    except Exception:
        return None
    return None

# 4. 全銘柄並列スキャン
detected_list = []
with ThreadPoolExecutor(max_workers=25) as executor:
    futures = {executor.submit(analyze_stage2, code): code for code in tickers}
    for f in as_completed(futures):
        res = f.result()
        if res:
            detected_list.append(res)

if not DISCORD_WEBHOOK_URL:
    print("エラー: DISCORD_WEBHOOK_URL が設定されていません。")
    sys.exit(1)

# 5. Discord通知処理
if not detected_list:
    payload = {"content": "📢 **【本日のStage 2 トレンド＆リーダー株 スキャン結果】**\n本日、東証全体で厳格なStage 2条件を満たす銘柄はありませんでした。"}
    r = requests.post(DISCORD_WEBHOOK_URL, json=payload)
    print("通知完了 (0件)")
    sys.exit(0)

detected_list = sorted(detected_list, key=lambda x: x["スコア"], reverse=True)

# サマリー送信
summary_text = f"🚀 **【本日のStage 2 最強トレンド＆リーダー株 検出結果: {len(detected_list)} 銘柄】**\n"
for rank, d in enumerate(detected_list[:10], 1):
    summary_text += f"`第{rank}位 ({d['スコア']}点)` **{d['コード']} {d['銘柄名']}** ({d['市場']}) | 現在値: {d['現在値']}円 | 状態: `{d['推奨アクション']}` | ブレイク帯: `{d['ブレイク買い帯']}` | 押し目帯: `{d['押し目買い帯']}`\n"

requests.post(DISCORD_WEBHOOK_URL, json={"content": summary_text})

# チャート画像生成と送信（上位5銘柄）
for rank, item in enumerate(detected_list[:5], 1):
    df_p = item["df"]
    high52_p = item["high52"]
    tp1_p = item["target_tp1"]
    tp2_p = item["target_tp2"]
    stop_p = item["stop_loss"]
    
    fig = plt.figure(figsize=(15.8, 6.4))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.32, 3.0], height_ratios=[3.2, 1.0], figure=fig, hspace=0.04, wspace=0.18)
    
    ax_info = fig.add_subplot(gs[:, 0])
    ax_main = fig.add_subplot(gs[0, 1])
    ax_vol = fig.add_subplot(gs[1, 1], sharex=ax_main)
    
    ax_info.axis('off')
    status_color = "#0B7285"
    
    panel_text = (
        f"【第 {rank} 位】 スコア: {item['スコア']} 点\n"
        f"────────────────────────\n"
        f"コード: {item['コード']} ({item['市場']})\n"
        f"銘柄名: {item['銘柄名']}\n\n"
        f"▼ 売買戦略・エントリー帯\n"
        f" 💡 判断: {item['推奨アクション']}\n"
        f" [買1] ブレイク帯: {item['ブレイク買い帯']}\n"
        f" [買2] 押し目帯  : {item['押し目買い帯']}\n"
        f" [利1] 中期目標  : {item['中期目標(+30%)']} (+30%)\n"
        f" [利2] 大相場目標: {item['大相場目標(+60%)']} (+60%)\n"
        f" [撤退] 防衛ライン: {item['防衛ライン']}\n"
        f" [比率] RR比     : {item['RR比']}\n\n"
        f"▼ トレンド指標\n"
        f"・52週高値まで  : {item['52週高値まで']}\n"
        f"・52週安値から  : {item['52週安値から']}\n"
        f"・半年リターン  : {item['半年リターン']}\n"
        f"・200日線の傾き : {item['200日線傾き']}\n\n"
        f"▼ 現在価格・出来高\n"
        f"・現在値: {item['現在値']} 円 | 出来高比: {item['出来高急増比']}\n"
        f"・売買代金: {item['売買代金']}"
    )
    
    ax_info.text(
        0.02, 0.98, panel_text,
        transform=ax_info.transAxes,
        fontsize=9.0,
        verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.8', facecolor='#FAFAFA', edgecolor=status_color, linewidth=2.0),
        color='black',
        linespacing=1.23
    )
    
    high52_series = pd.Series([high52_p] * len(df_p), index=df_p.index)
    tp1_series = pd.Series([tp1_p] * len(df_p), index=df_p.index)
    tp2_series = pd.Series([tp2_p] * len(df_p), index=df_p.index)
    stop_series = pd.Series([stop_p] * len(df_p), index=df_p.index)
    
    sma50_p = df_p['Close'].rolling(50).mean()
    sma150_p = df_p['Close'].rolling(150).mean()
    sma200_p = df_p['Close'].rolling(200).mean()
    
    apds = [
        mpf.make_addplot(high52_series, ax=ax_main, color='crimson', linestyle='--', width=1.4), # 赤破線: 52週高値ブレイクライン
        mpf.make_addplot(tp1_series, ax=ax_main, color='forestgreen', linestyle=':', width=1.3),   # 緑点線: 中期目標(+30%)
        mpf.make_addplot(tp2_series, ax=ax_main, color='darkgreen', linestyle='--', width=1.3),     # 深緑破線: 大相場目標(+60%)
        mpf.make_addplot(stop_series, ax=ax_main, color='navy', linestyle=':', width=1.3),          # 紺点線: 防衛ライン
        mpf.make_addplot(sma50_p, ax=ax_main, color='orange', width=1.3),                           # 橙実線: 50日線(押し目買い基準)
        mpf.make_addplot(sma150_p, ax=ax_main, color='blue', width=1.1),
        mpf.make_addplot(sma200_p, ax=ax_main, color='purple', width=1.3)
    ]
    
    mpf.plot(df_p, type='candle', ax=ax_main, volume=ax_vol, addplot=apds, style='yahoo', datetime_format='%Y-%m', xrotation=20)
    ax_main.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    ax_main.set_title(f"[第{rank}位 / {item['スコア']}点] {item['コード']} {item['銘柄名']} - (赤破線:高値ブレイク / 橙線:50日線押し目 / 緑:利確 / 紺:防衛)", fontsize=10.0, pad=8)
    ax_main.set_ylabel("株価 (JPY)", fontsize=9.5)
    ax_vol.set_ylabel("出来高", fontsize=9.0)
    
    img_filename = f"stage2_{item['コード']}.png"
    plt.savefig(img_filename, bbox_inches='tight', dpi=130)
    plt.close()
    
    with open(img_filename, "rb") as f:
        requests.post(DISCORD_WEBHOOK_URL, files={"file": (img_filename, f, "image/png")})
    
    time.sleep(1)

print("処理完了")
