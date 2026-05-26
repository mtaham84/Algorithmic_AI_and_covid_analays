import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import warnings
warnings.filterwarnings('ignore')

# ========== 1. LOAD DATA ==========
df = pd.read_csv('/home/taha/Downloads/stock_data.csv', parse_dates=['Date'], index_col='Date')
df = df.sort_index()
df.columns = [col.lower() for col in df.columns]

# ========== 2. TECHNICAL INDICATORS ==========
def calculate_features(data):
    df_i = data.copy()
    
    for lag in [1, 2, 3, 5, 10, 20]:
        df_i[f'return_lag_{lag}'] = df_i['close'].pct_change(lag)
    
    for period in [5, 10, 20, 50]:
        df_i[f'sma_{period}'] = df_i['close'].rolling(period, min_periods=1).mean()
        df_i[f'price_sma_{period}_ratio'] = (df_i['close'] - df_i[f'sma_{period}']) / df_i[f'sma_{period}']
    
    df_i['ema_12'] = df_i['close'].ewm(span=12, adjust=False).mean()
    df_i['ema_26'] = df_i['close'].ewm(span=26, adjust=False).mean()
    df_i['macd'] = df_i['ema_12'] - df_i['ema_26']
    df_i['macd_signal'] = df_i['macd'].ewm(span=9, adjust=False).mean()
    df_i['macd_diff'] = df_i['macd'] - df_i['macd_signal']
    
    delta = df_i['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / (loss + 1e-10)
    df_i['rsi'] = 100 - (100 / (1 + rs))
    df_i['rsi'] = df_i['rsi'].fillna(50)
    
    df_i['bb_middle'] = df_i['close'].rolling(20, min_periods=1).mean()
    bb_std = df_i['close'].rolling(20, min_periods=1).std()
    df_i['bb_upper'] = df_i['bb_middle'] + (bb_std * 2)
    df_i['bb_lower'] = df_i['bb_middle'] - (bb_std * 2)
    df_i['bb_position'] = (df_i['close'] - df_i['bb_lower']) / (df_i['bb_upper'] - df_i['bb_lower'] + 1e-10)
    df_i['bb_position'] = df_i['bb_position'].fillna(0.5)
    
    for period in [5, 10, 20]:
        df_i[f'volatility_{period}'] = df_i['close'].pct_change().rolling(period).std()
    
    df_i['volume_sma_10'] = df_i['volume'].rolling(10, min_periods=1).mean()
    df_i['volume_ratio'] = df_i['volume'] / (df_i['volume_sma_10'] + 1e-10)
    df_i['volume_ratio'] = df_i['volume_ratio'].fillna(1)
    df_i['volume_change'] = df_i['volume'].pct_change().fillna(0)
    
    df_i['high_low_ratio'] = (df_i['high'] - df_i['low']) / (df_i['close'] + 1e-10)
    df_i['close_open_ratio'] = (df_i['close'] - df_i['open']) / (df_i['open'] + 1e-10)
    
    for period in [5, 10]:
        df_i[f'momentum_{period}'] = df_i['close'] - df_i['close'].shift(period)
        df_i[f'roc_{period}'] = ((df_i['close'] - df_i['close'].shift(period)) / (df_i['close'].shift(period) + 1e-10)) * 100
    
    df_i = df_i.fillna(0)
    return df_i

df = calculate_features(df)

# ========== 3. CREATE LABELS ==========
def create_labels(data):
    data = data.copy()
    data['target'] = (data['close'].shift(-1) > data['close']).astype(int)
    data = data.dropna(subset=['target'])
    return data

df = create_labels(df)

# ========== 4. TRAIN MODEL UNTIL DATE ==========
def train_model_until_date(train_data, until_date):
    subset = train_data[train_data.index <= until_date].copy()
    if len(subset) < 50:
        return None, None, None
    
    feature_cols = [col for col in subset.columns if col not in ['target', 'open', 'high', 'low', 'close', 'volume', 'name']]
    X = subset[feature_cols]
    y = subset['target']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_split=20,
        min_samples_leaf=12,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_scaled, y)
    return model, scaler, feature_cols

# ========== 5. TRADING STRATEGY WITH RETRAIN ==========
def run_strategy_with_retrain(data, start_date, end_date, retrain_freq=5):
    test_data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    if len(test_data) < 20:
        return None, None, None, None, 0, 0, 0, []
    
    initial_capital = 100.0
    capital = initial_capital
    equity_curve = [capital]
    equity_dates = [test_data.index[0]]
    
    has_position = False
    entry_price = 0
    entry_date = None
    entry_capital = capital
    trades = []
    trade_details = []
    
    last_retrain_index = -retrain_freq
    model = None
    scaler = None
    feature_cols = None
    
    for i in range(len(test_data) - 1):
        current_date = test_data.index[i]
        current_price = test_data.iloc[i]['close']
        
        if i - last_retrain_index >= retrain_freq:
            model, scaler, feature_cols = train_model_until_date(data, current_date - pd.Timedelta(days=1))
            last_retrain_index = i
            if model is None:
                prob_up = 0.5
            else:
                X_current = test_data.loc[[current_date], feature_cols].fillna(0)
                X_scaled = scaler.transform(X_current)
                prob_up = model.predict_proba(X_scaled)[0, 1]
        else:
            if model is not None:
                X_current = test_data.loc[[current_date], feature_cols].fillna(0)
                X_scaled = scaler.transform(X_current)
                prob_up = model.predict_proba(X_scaled)[0, 1]
            else:
                prob_up = 0.5
        
        threshold = 0.55
        stop_loss = -0.03
        take_profit = 0.05
        
        if has_position:
            pnl = (current_price - entry_price) / entry_price
            if pnl <= stop_loss or pnl >= take_profit:
                capital = capital * (1 + pnl)
                trades.append({'type': 'SELL', 'price': current_price, 'date': current_date, 'return': pnl})
                trade_details.append({
                    'Buy Date': entry_date.strftime('%Y-%m-%d'),
                    'Buy Price': round(entry_price, 2),
                    'Sell Date': current_date.strftime('%Y-%m-%d'),
                    'Sell Price': round(current_price, 2),
                    'Return %': round(pnl * 100, 2),
                    'Capital Start': round(entry_capital, 2),
                    'Capital End': round(capital, 2)
                })
                has_position = False
                equity_curve.append(capital)
                equity_dates.append(current_date)
                continue
        
        buy_signal = (prob_up > threshold) and not has_position
        sell_signal = (prob_up < 1 - threshold) and has_position
        
        if buy_signal:
            if has_position:
                pnl = (current_price - entry_price) / entry_price
                capital = capital * (1 + pnl)
                trades.append({'type': 'SELL', 'price': current_price, 'date': current_date, 'return': pnl})
                trade_details.append({
                    'Buy Date': entry_date.strftime('%Y-%m-%d'),
                    'Buy Price': round(entry_price, 2),
                    'Sell Date': current_date.strftime('%Y-%m-%d'),
                    'Sell Price': round(current_price, 2),
                    'Return %': round(pnl * 100, 2),
                    'Capital Start': round(entry_capital, 2),
                    'Capital End': round(capital, 2)
                })
                has_position = False
                equity_curve.append(capital)
                equity_dates.append(current_date)
            
            entry_price = current_price
            entry_date = current_date
            entry_capital = capital
            has_position = True
            trades.append({'type': 'BUY', 'price': current_price, 'date': current_date})
            equity_curve.append(capital)
            equity_dates.append(current_date)
            
        elif sell_signal and has_position:
            pnl = (current_price - entry_price) / entry_price
            capital = capital * (1 + pnl)
            trades.append({'type': 'SELL', 'price': current_price, 'date': current_date, 'return': pnl})
            trade_details.append({
                'Buy Date': entry_date.strftime('%Y-%m-%d'),
                'Buy Price': round(entry_price, 2),
                'Sell Date': current_date.strftime('%Y-%m-%d'),
                'Sell Price': round(current_price, 2),
                'Return %': round(pnl * 100, 2),
                'Capital Start': round(entry_capital, 2),
                'Capital End': round(capital, 2)
            })
            has_position = False
            equity_curve.append(capital)
            equity_dates.append(current_date)
    
    if has_position:
        last_price = test_data.iloc[-1]['close']
        last_date = test_data.index[-1]
        pnl = (last_price - entry_price) / entry_price
        capital = capital * (1 + pnl)
        trades.append({'type': 'SELL', 'price': last_price, 'date': last_date, 'return': pnl})
        trade_details.append({
            'Buy Date': entry_date.strftime('%Y-%m-%d'),
            'Buy Price': round(entry_price, 2),
            'Sell Date': last_date.strftime('%Y-%m-%d'),
            'Sell Price': round(last_price, 2),
            'Return %': round(pnl * 100, 2),
            'Capital Start': round(entry_capital, 2),
            'Capital End': round(capital, 2)
        })
        equity_curve.append(capital)
        equity_dates.append(last_date)
    
    equity_curve_series = pd.Series(equity_curve, index=equity_dates)
    completed_trades = [t for t in trades if t['type'] == 'SELL']
    total_trades = len(completed_trades)
    winning_trades = sum(1 for t in completed_trades if t.get('return', 0) > 0)
    total_trade_return_pct = sum(t.get('return', 0) for t in completed_trades) * 100
    total_return_percent = (capital - initial_capital) / initial_capital * 100
    final_capital = capital
    
    signals_df = test_data[['close']].copy()
    signals_df['signal'] = 0
    for trade in [t for t in trades if t['type'] == 'BUY']:
        if trade['date'] in signals_df.index:
            signals_df.loc[trade['date'], 'signal'] = 1
    for trade in [t for t in trades if t['type'] == 'SELL']:
        if trade['date'] in signals_df.index:
            signals_df.loc[trade['date'], 'signal'] = -1
    
    return equity_curve_series, signals_df, total_return_percent, final_capital, total_trades, winning_trades, total_trade_return_pct, trade_details

# ========== 6. FUTURE PREDICTION (50 DAYS) ==========
def predict_future_trend(data, prediction_days=50, plot_canvas=None, end_date=None):
    if end_date is not None:
        if end_date not in data.index:
            available_dates = data.index[data.index <= end_date]
            if len(available_dates) == 0:
                return None, None, None, None
            end_date = available_dates[-1]
        train_data = data[data.index <= end_date].copy()
    else:
        train_data = data.copy()
        end_date = data.index[-1]
    
    df_train = train_data[['open', 'high', 'low', 'close', 'volume']].copy()
    df_train = df_train.ffill().bfill()
    
    features = ['open', 'high', 'low', 'volume']
    X = df_train[features].values
    y = df_train['close'].values
    
    if len(X) < 100:
        return None, None, None, None
    
    model = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X, y)
    
    last_row = df_train.iloc[-1].copy()
    future_dates = pd.date_range(start=end_date + pd.Timedelta(days=1), periods=prediction_days)
    future_prices = []
    hist_returns = train_data['close'].pct_change().dropna()
    vol = hist_returns.std() if len(hist_returns) > 0 else 0.02
    
    for _ in range(prediction_days):
        X_pred = np.array([[last_row['open'], last_row['high'], last_row['low'], last_row['volume']]])
        pred_close = model.predict(X_pred)[0]
        noise = np.random.normal(0, vol * 0.3)
        pred_close = pred_close * (1 + noise)
        pred_close = max(pred_close, last_row['close'] * 0.85)
        future_prices.append(pred_close)
        
        new_row = last_row.copy()
        new_row['open'] = pred_close * (1 + np.random.uniform(-0.008, 0.008))
        new_row['high'] = pred_close * (1 + np.random.uniform(0, 0.015))
        new_row['low'] = pred_close * (1 - np.random.uniform(0, 0.015))
        new_row['close'] = pred_close
        new_row['volume'] = last_row['volume'] * (1 + np.random.uniform(-0.03, 0.03))
        last_row = new_row
    
    pred_series = pd.Series(future_prices)
    support = pred_series.quantile(0.25)
    resistance = pred_series.quantile(0.75)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor('#f0f0f0')
    hist_days = min(100, len(train_data))
    hist_prices = train_data['close'].iloc[-hist_days:]
    hist_dates = train_data.index[-hist_days:]
    ax.plot(hist_dates, hist_prices, label='Historical Price', color='#1a237e', linewidth=1.5, alpha=0.8)
    ax.plot(future_dates, future_prices, label=f'Predicted Price ({prediction_days} days)', color='#ff6f00', linewidth=2, linestyle='-', marker='o', markersize=3)
    upper_band = pred_series * (1 + vol * 1.5)
    lower_band = pred_series * (1 - vol * 1.5)
    ax.fill_between(future_dates, lower_band, upper_band, alpha=0.2, color='gray', label='Confidence Band')
    ax.axhline(y=support, color='#2e7d32', linestyle=':', linewidth=1.5, label=f'Support (${support:.2f})')
    ax.axhline(y=resistance, color='#c62828', linestyle=':', linewidth=1.5, label=f'Resistance (${resistance:.2f})')
    start_price = future_prices[0]
    end_price = future_prices[-1]
    pct_change = (end_price - start_price) / start_price * 100
    trend_text = f'📈 Uptrend: +{pct_change:.1f}%' if pct_change > 0 else f'📉 Downtrend: {pct_change:.1f}%'
    trend_color = '#2e7d32' if pct_change > 0 else '#c62828'
    ax.annotate(trend_text, xy=(0.02, 0.95), xycoords='axes fraction', fontsize=12,
                color=trend_color, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    ax.set_title(f'{prediction_days}-Day Future Price Trend (from {end_date.date()})', fontsize=14, fontweight='bold')
    ax.set_ylabel('Price ($)')
    ax.set_xlabel('Date')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if plot_canvas is not None:
        for widget in plot_canvas.winfo_children():
            widget.destroy()
        canvas = FigureCanvasTkAgg(fig, master=plot_canvas)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, plot_canvas)
        toolbar.update()
    else:
        plt.show()
    
    return future_dates, future_prices, support, resistance

# ========== 7. TKINTER GUI ==========
class TradingApp:
    def __init__(self, root, data):
        self.root = root
        self.data = data
        self.root.title("ML Trading Strategy - Retrain Every 5 Days")
        self.root.geometry("1400x1050")
        
        top_frame = tk.Frame(root, padx=10, pady=10, bg='lightgray')
        top_frame.pack(fill=tk.X)
        
        tk.Label(top_frame, text="Machine Learning Trading System (Retrain Every 5 Days)", 
                font=("Arial", 16, "bold"), bg='lightgray').pack(pady=5)
        
        select_frame = tk.Frame(top_frame, bg='lightgray')
        select_frame.pack(pady=10)
        
        tk.Label(select_frame, text="Start Date:", font=("Arial", 12), bg='lightgray').pack(side=tk.LEFT, padx=5)
        self.start_date_var = tk.StringVar()
        self.start_combo = ttk.Combobox(select_frame, textvariable=self.start_date_var, width=18, state="readonly")
        self.start_combo.pack(side=tk.LEFT, padx=5)
        
        tk.Label(select_frame, text="End Date:", font=("Arial", 12), bg='lightgray').pack(side=tk.LEFT, padx=5)
        self.end_date_var = tk.StringVar()
        self.end_combo = ttk.Combobox(select_frame, textvariable=self.end_date_var, width=18, state="readonly")
        self.end_combo.pack(side=tk.LEFT, padx=5)
        
        self.run_button = tk.Button(select_frame, text="Run Strategy", command=self.run_strategy,
                                    bg="#2E7D32", fg="white", font=("Arial", 12, "bold"), padx=15, pady=5)
        self.run_button.pack(side=tk.LEFT, padx=20)
        
        self.predict_button = tk.Button(select_frame, text="Predict 50-Day Trend", command=self.predict_future,
                                        bg="#FF6F00", fg="white", font=("Arial", 12, "bold"), padx=15, pady=5)
        self.predict_button.pack(side=tk.LEFT, padx=20)
        
        self.result_label = tk.Label(top_frame, text="", font=("Arial", 13), bg='lightgray', fg="#1565C0")
        self.result_label.pack(pady=8)
        
        self.status_label = tk.Label(top_frame, text="Ready | Data loaded", 
                                     font=("Arial", 10), bg='lightgray', fg="gray")
        self.status_label.pack()
        
        main_pane = tk.PanedWindow(root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        chart_frame = tk.Frame(main_pane)
        main_pane.add(chart_frame, width=800)
        
        details_frame = tk.Frame(main_pane)
        main_pane.add(details_frame, width=500)
        
        self.tree = ttk.Treeview(details_frame, columns=('Buy Date', 'Buy Price', 'Sell Date', 'Sell Price', 'Return %', 'Capital Start', 'Capital End'), show='headings', height=20)
        self.tree.heading('Buy Date', text='Buy Date')
        self.tree.heading('Buy Price', text='Buy Price ($)')
        self.tree.heading('Sell Date', text='Sell Date')
        self.tree.heading('Sell Price', text='Sell Price ($)')
        self.tree.heading('Return %', text='Return (%)')
        self.tree.heading('Capital Start', text='Capital Start ($)')
        self.tree.heading('Capital End', text='Capital End ($)')
        for col in self.tree['columns']:
            self.tree.column(col, width=100)
        
        scrollbar = ttk.Scrollbar(details_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        tk.Label(details_frame, text="Trade Details (Buy -> Sell)", font=("Arial", 12, "bold")).pack(pady=5)
        
        self.figure_frame = chart_frame
        self.fig = None
        self.canvas = None
        
        self.prediction_frame = tk.Frame(root)
        self.prediction_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        dates = self.data.index.strftime('%Y-%m-%d').tolist()
        if len(dates) == 0:
            messagebox.showerror("Error", "No data available!")
            return
        
        self.start_combo['values'] = dates
        self.end_combo['values'] = dates
        min_train_days = 300
        if len(dates) > min_train_days:
            self.start_combo.set(dates[min_train_days])
        else:
            self.start_combo.set(dates[len(dates)//3] if len(dates) > 10 else dates[0])
        self.end_combo.set(dates[-1])
        self.status_label.config(text=f"Ready | {len(dates)} days | Range: {dates[0]} to {dates[-1]}")
    
    def run_strategy(self):
        try:
            start_date = pd.to_datetime(self.start_date_var.get())
            end_date = pd.to_datetime(self.end_date_var.get())
            if start_date >= end_date:
                messagebox.showerror("Error", "Start date must be before end date")
                return
            
            train_data_before = self.data[self.data.index < start_date]
            if len(train_data_before) < 50:
                messagebox.showerror("Error", f"Not enough training data before start date. Only {len(train_data_before)} days.")
                return
            
            self.status_label.config(text="Running strategy with retraining every 5 days...", fg="orange")
            self.result_label.config(text="Running... Please wait", fg="orange")
            self.root.update()
            
            result = run_strategy_with_retrain(self.data, start_date, end_date, retrain_freq=5)
            if result[0] is None:
                messagebox.showerror("Error", "Not enough data in selected date range")
                self.status_label.config(text="Execution failed", fg="red")
                return
            
            equity_curve, signals_df, total_return, final_capital, trades, winning_trades, trade_profit, trade_details = result
            win_rate = (winning_trades / trades * 100) if trades > 0 else 0
            avg_return = (trade_profit / trades) if trades > 0 else 0
            
            if total_return > 0:
                result_text = f"💰 Final Capital: ${final_capital:.2f} | 📈 Total Return: +{total_return:.2f}% | 📊 Trades: {trades} | 🎯 Win Rate: {win_rate:.1f}% | 📈 Avg Trade: {avg_return:.2f}%"
                result_color = "#2E7D32"
            else:
                result_text = f"💰 Final Capital: ${final_capital:.2f} | 📉 Total Return: {total_return:.2f}% | 📊 Trades: {trades} | 🎯 Win Rate: {win_rate:.1f}% | 📉 Avg Trade: {avg_return:.2f}%"
                result_color = "#C62828"
            
            self.result_label.config(text=result_text, fg=result_color)
            self.status_label.config(text="Complete", fg="green")
            
            for row in self.tree.get_children():
                self.tree.delete(row)
            for trade in trade_details:
                self.tree.insert('', tk.END, values=(
                    trade['Buy Date'], trade['Buy Price'], trade['Sell Date'], trade['Sell Price'],
                    trade['Return %'], trade['Capital Start'], trade['Capital End']
                ))
            
            self.plot_results(equity_curve, signals_df, start_date, end_date)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error: {str(e)}")
            self.status_label.config(text=f"Error: {str(e)[:50]}", fg="red")
    
    def plot_results(self, equity_curve, signals_df, start_date, end_date):
        for widget in self.figure_frame.winfo_children():
            widget.destroy()
        
        self.fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        self.fig.patch.set_facecolor('#f0f0f0')
        ax1.plot(signals_df.index, signals_df['close'], label='Close Price', color='#1a237e', linewidth=1.5, alpha=0.8)
        buy = signals_df[signals_df['signal'] == 1]
        sell = signals_df[signals_df['signal'] == -1]
        if len(buy) > 0:
            ax1.scatter(buy.index, buy['close'], color='#2e7d32', marker='^', s=120, label='Buy Signal', zorder=5)
        if len(sell) > 0:
            ax1.scatter(sell.index, sell['close'], color='#c62828', marker='v', s=120, label='Sell Signal', zorder=5)
        ax1.set_ylabel('Price ($)')
        ax1.set_title(f'Retrain Every 5 Days - {start_date.date()} to {end_date.date()}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(equity_curve.index, equity_curve.values, label='Portfolio Value', color='#1565c0', linewidth=2)
        ax2.axhline(y=100, color='gray', linestyle='--', label='Initial $100')
        ax2.fill_between(equity_curve.index, 100, equity_curve.values, where=(equity_curve.values >= 100), color='#a5d6a7', alpha=0.3)
        ax2.fill_between(equity_curve.index, 100, equity_curve.values, where=(equity_curve.values < 100), color='#ef9a9a', alpha=0.3)
        ax2.set_ylabel('Portfolio Value ($)')
        ax2.set_xlabel('Date')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.figure_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, self.figure_frame)
        toolbar.update()
    
    def predict_future(self):
        try:
            end_date = pd.to_datetime(self.end_date_var.get())
            self.status_label.config(text=f"Predicting 50-day trend from {end_date.date()}...", fg="orange")
            self.root.update()
            res = predict_future_trend(self.data, 50, self.prediction_frame, end_date)
            if res[0] is not None:
                self.status_label.config(text=f"Prediction complete. Support: ${res[2]:.2f}, Resistance: ${res[3]:.2f}", fg="green")
            else:
                self.status_label.config(text="Prediction failed: insufficient data", fg="red")
        except Exception as e:
            messagebox.showerror("Error", f"Prediction error: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = TradingApp(root, df)
    root.mainloop()