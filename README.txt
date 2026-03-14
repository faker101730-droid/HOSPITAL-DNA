病院DNAアプリ Ver1

■ ファイル構成
- app.py
  Streamlit本体です。

■ 起動方法
1. このフォルダをローカルに置く
2. ターミナルでこのフォルダへ移動
3. 以下を実行
   streamlit run app.py

■ 必要ライブラリ
- streamlit
- pandas
- numpy
- plotly

例:
pip install streamlit pandas numpy plotly

■ 想定データ
1) hospital_monthly
   必須列:
   year_month, inpatient_revenue, dpc_revenue, patient_days,
   new_admissions, alos, revenue_per_day, surgery_count,
   surgery_revenue, bed_occupancy

2) dept_monthly
   必須列:
   year_month, department, inpatient_revenue, dpc_revenue,
   patient_days, new_admissions, alos, revenue_per_day,
   surgery_count, surgery_revenue

3) referral_monthly
   必須列:
   year_month, area, referral_count, sr, institution_count

4) referral_facility_monthly
   必須列:
   year_month, area, facility_name, referral_count, sr

■ year_month形式
- 2025-04
- 2025/04/01
- 2025-04-01
このあたりなら読めるようにしています。

■ このVer1でできること
- 病院全体のDNA総合判定
- 7DNAレーダー表示
- DNA別詳細コメント
- 診療科別DNA表示
- 月次推移表示

■ 注意
- 前年同月データが無い項目はスコア計算できません。
- まずは土台版です。列名合わせやデータ加工工場との接続を次にやると強いです。
