HUONG DAN CHAY UNG DUNG DU DOAN GIA NHA

1. Cai Python 3.10 tro len va Visual Studio Code.
2. Giai nen thu muc du_doan_gia_nha.
3. Mo Visual Studio Code > File > Open Folder > chon thu muc du_doan_gia_nha.
4. Mo Terminal > New Terminal.
5. Tao moi truong ao (khuyen nghi):
   py -m venv .venv
   .venv\Scripts\activate
6. Cai thu vien:
   py -m pip install -r requirements.txt
7. Chay ung dung:
   py -m streamlit run app.py
8. Trinh duyet se mo ung dung Streamlit. Neu khong tu mo, vao:
   http://localhost:8501

LAN DAU CHAY CAN INTERNET de tai housing_data.csv. Tep CSV se duoc luu trong cung thu muc.
Ung dung tu dong tao house_price_pipeline.joblib va prediction_history.json sau khi bam du doan.

LUU Y VE SO LIEU:
- Ma nguon dung bo Housing.csv cong khai co 545 dong va cac cot duoc mo ta trong bao cao.
- Gia duoc chia cho 1.000.000 de hien thi gon theo quy uoc bao cao. Don vi tien te goc cua bo du lieu cong khai khong duoc xac nhan la VND; can xac minh truoc khi goi ket qua la ty VNĐ.
- Chi so MAE/RMSE/R2 co the khac bao cao neu bo du lieu, phien ban thu vien hoac thiet lap mo hinh khac nhau.
