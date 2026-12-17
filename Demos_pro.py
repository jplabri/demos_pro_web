import pandas as pd
import numpy as np
import streamlit as st
from io import StringIO, BytesIO
import hashlib
import re


# =========================================================
# MOTOR DEMOGRÁFICO
# =========================================================
class TablaVidaAragon:
    def __init__(self, datos):
        self.df = pd.DataFrame(datos).copy()
        self._preparar_datos_completos()
        self.avisos_cierre = {}

    def _preparar_datos_completos(self):
        df = self.df

        df['Pob_Hombres'] = (df['Pob_Total'] - df['Pob_Mujeres']).clip(lower=1)
        df['Defunciones_Hombres'] = (df['Defunciones_Total'] - df['Defunciones_Mujeres']).clip(lower=0)

        for col in [
            'Migraciones_Total', 'Migraciones_Mujeres',
            'Nacimientos_Total', 'Nacimientos_Mujeres'
        ]:
            if col not in df.columns:
                df[col] = 0

    def _tabla_vida_clasica(self, sexo='total'):
        """Tabla de vida clásica con mx, ax, qx, lx, dx, Lx, Tx y ex."""
        df = self.df

        if sexo == 'mujeres':
            kP = 'Pob_Mujeres'
            kD = 'Defunciones_Mujeres'
        elif sexo == 'hombres':
            kP = 'Pob_Hombres'
            kD = 'Defunciones_Hombres'
        else:
            kP = 'Pob_Total'
            kD = 'Defunciones_Total'

        n = df['Amplitud'].values.astype(float)
        P = df[kP].values.astype(float)
        D = df[kD].values.astype(float)

        P_safe = np.where(P == 0, 1e-9, P)
        mx = D / P_safe

        ax = np.zeros_like(mx)
        for i, ni in enumerate(n):
            if i == 0:
                ax[i] = 0.1
            elif i == 1:
                ax[i] = 1.5
            else:
                ax[i] = ni / 2

        qx = (n * mx) / (1 + (n - ax) * mx)
        qx = np.clip(qx, 0, 1)
        # Si el grupo abierto no tiene mortalidad estimable, reagrupar
        # con el anterior hasta obtener exposición y defunciones positivas.
        fin = len(n) - 1
        while fin > 0 and (P[fin:].sum() <= 0 or D[fin:].sum() <= 0):
            fin -= 1
        if fin < len(n) - 1:
            if P[fin:].sum() <= 0 or D[fin:].sum() <= 0:
                mx[fin] = np.nan
            mx[fin] = D[fin:].sum() / P[fin:].sum()
            self.avisos_cierre[sexo] = f'Cierre efectivo en {str(df.EDADES.iloc[fin]).split("-")[0].rstrip("+")}+ por falta de defunciones o exposición en el último grupo.'
        qx[fin] = 1.0
        qx[fin+1:] = 0.0

        lx = [100000.0]
        for q in qx[:-1]:
            lx.append(lx[-1] * (1 - q))
        lx = np.array(lx)

        dx = lx * qx

        Lx = np.zeros_like(lx)
        for i in range(len(n)):
            if i < fin:
                Lx[i] = n[i] * lx[i + 1] + ax[i] * dx[i]
            elif i == fin:
                Lx[i] = lx[i] / mx[i] if mx[i] > 0 else np.nan

        Tx = np.flip(np.cumsum(np.flip(Lx)))
        ex = np.divide(Tx, lx, out=np.full_like(Tx, np.nan), where=lx > 0)

        return pd.DataFrame({
            'EDADES': df['EDADES'],
            'n': n,
            'Poblacion': P,
            'Defunciones': D,
            'mx': mx,
            'ax': ax,
            'qx': qx,
            'l_x': lx,
            'd_x': dx,
            'L_x': Lx,
            'T_x': Tx,
            'e_x': ex
        })

    def calcular_tabla_vida_completa(self, sexo='total'):
        tv = self._tabla_vida_clasica(sexo)
        return pd.DataFrame({
            'EDADES': tv['EDADES'],
            'n': tv['n'],
            'Poblacion': tv['Poblacion'].round(3),
            'Defunciones': tv['Defunciones'].round(3),
            'q_x': tv['qx'].round(6),
            'l_x': tv['l_x'].round(1),
            'n_d_x': tv['d_x'].round(1),
            'n_L_x': tv['L_x'].round(1),
            'T_x': tv['T_x'].round(1),
            'e_x': tv['e_x'].round(3),
        })

    def calcular_esperanza_vida_directa(self):
        tvT = self._tabla_vida_clasica('total')
        tvH = self._tabla_vida_clasica('hombres')
        tvM = self._tabla_vida_clasica('mujeres')
        return float(tvT.e_x.iloc[0]), float(tvH.e_x.iloc[0]), float(tvM.e_x.iloc[0])

    def _calcular_Sx(self, tabla):
        P0 = tabla['Poblacion'].to_numpy(dtype=float)
        D0 = tabla['Defunciones'].to_numpy(dtype=float)
        m = np.divide(D0, P0, out=np.zeros_like(D0), where=P0>0)
        n = tabla['n'].to_numpy(dtype=float)
        a = tabla['ax'].to_numpy(dtype=float)
        Sx = (1-np.clip(n*m/(1+(n-a)*m),0,1))[:-1].tolist()
        # Retención quinquenal aproximada del grupo abierto: hazard constante.
        P = tabla['Poblacion'].to_numpy(dtype=float)
        D = tabla['Defunciones'].to_numpy(dtype=float)
        j = len(P)-1
        while j > 0 and (P[j:].sum() <= 0 or D[j:].sum() <= 0):
            j -= 1
        tasa = D[j:].sum()/P[j:].sum() if P[j:].sum() > 0 else 0
        Sx.append(float(np.exp(-5*tasa)))
        return Sx

    def calcular_indicadores_reproductivos(self):
        try:
            tabla_m = self.calcular_tabla_vida_completa('mujeres')
            df = self.df

            fx = []
            for i in range(len(df)):
                if df['Pob_Mujeres'].iloc[i] > 0:
                    fx.append(df['Nacimientos_Mujeres'].iloc[i] / df['Pob_Mujeres'].iloc[i] * df['Amplitud'].iloc[i])
                else:
                    fx.append(0.0)

            lx = tabla_m['l_x'] / 100000.0
            Ro = sum(lx.iloc[i] * fx[i] for i in range(len(fx)))

            if Ro > 0:
                edades_medias = []
                for edad in df['EDADES']:
                    if edad == '0':
                        edades_medias.append(0)
                    elif edad.endswith('+'):
                        edades_medias.append(float(edad[:-1]) + 2.5)
                    else:
                        a, b = edad.split('-')
                        edades_medias.append((float(a) + float(b)) / 2)

                Tc = sum(edades_medias[i] * lx.iloc[i] * fx[i] for i in range(len(fx))) / Ro
                r = np.log(Ro) / Tc
                lam = np.exp(r)
            else:
                Tc = 0
                r = 0
                lam = 0

            return Ro, Tc, r, lam
        except Exception:
            return 0, 0, 0, 0

    def indicadores_basicos(self):
        df = self.df
        nac = df['Nacimientos_Total'].sum()
        defu = df['Defunciones_Total'].sum()
        mig = df['Migraciones_Total'].sum()
        pop = df['Pob_Total'].sum()

        TBN = nac / pop * 1000 if pop else 0
        TBM = defu / pop * 1000 if pop else 0
        defunciones_cero = df['Defunciones_Total'].iloc[0] if len(df) > 0 else 0
        TMI = (defunciones_cero / nac) * 1000 if nac else 0

        pop_h = df['Pob_Hombres'].sum()
        pop_m = df['Pob_Mujeres'].sum()
        RM = pop_h / pop_m * 100 if pop_m else 0

        crec_nat = nac - defu
        TCN = crec_nat / pop * 1000 if pop else 0

        return TBN, TBM, TMI, pop_h, pop_m, RM, mig, crec_nat, TCN

    def proyectar_poblacion_por_sexo(self, periodos=4, escenario='base'):
        tabla_h = self._tabla_vida_clasica('hombres')
        tabla_m = self._tabla_vida_clasica('mujeres')

        pob_h = self.df['Pob_Hombres'].tolist()
        pob_m = self.df['Pob_Mujeres'].tolist()

        proy = {
            'total': [self.df['Pob_Total'].tolist()],
            'hombres': [pob_h.copy()],
            'mujeres': [pob_m.copy()]
        }

        f = {'base': 1, 'conservador': 0.5, 'nulo': 0, 'alto': 1.5}.get(escenario, 1.0)
        mig_h = ((self.df['Migraciones_Total'] - self.df['Migraciones_Mujeres']) * f * 5).tolist()
        mig_m = (self.df['Migraciones_Mujeres'] * f * 5).tolist()

        Sx_h = self._calcular_Sx(tabla_h)
        Sx_m = self._calcular_Sx(tabla_m)

        fx = []
        for i in range(len(self.df)):
            if self.df['Pob_Mujeres'].iloc[i] > 0:
                fx.append(self.df['Nacimientos_Mujeres'].iloc[i] / self.df['Pob_Mujeres'].iloc[i] * self.df['Amplitud'].iloc[i])
            else:
                fx.append(0)

        for _ in range(periodos):
            new_h = [0] * len(pob_h)
            for i in range(1, len(pob_h)):
                new_h[i] = pob_h[i - 1] * Sx_h[i - 1]
            new_h[-1] += pob_h[-1] * Sx_h[-1]
            new_h = [new_h[i] + mig_h[i] for i in range(len(new_h))]

            new_m = [0] * len(pob_m)
            for i in range(1, len(pob_m)):
                new_m[i] = pob_m[i - 1] * Sx_m[i - 1]

            new_m[-1] += pob_m[-1] * Sx_m[-1]

            nac_total = 0
            for i in range(3, 10):
                if i < len(pob_m):
                    nac_total += pob_m[i] * fx[i]

            new_h[0] = nac_total * 0.51 * Sx_h[0]
            new_m[0] = nac_total * 0.49 * Sx_m[0]
            new_m = [new_m[i] + mig_m[i] for i in range(len(new_m))]

            total = [new_h[i] + new_m[i] for i in range(len(new_h))]

            pob_h = new_h
            pob_m = new_m

            proy['hombres'].append(pob_h)
            proy['mujeres'].append(pob_m)
            proy['total'].append(total)

        return proy


# =========================================================
# PLANTILLAS
# =========================================================
PLANTILLAS = {'Aragón': {'2025 · Intercensal': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t8717.5\t4181.5\t0\t0\t22\t8\t0.0\t0.0\n1-4\t4\t38214.0\t18655.5\t0\t0\t4\t3\t1031.0\t507.0\n5-9\t5\t58094.0\t28288.5\t0\t0\t2\t0\t1260.0\t613.0\n10-14\t5\t68286.5\t33167.5\t2\t2\t4\t0\t1551.0\t739.0\n15-19\t5\t73201.5\t34877.0\t149\t68\t16\t5\t2397.0\t998.0\n20-24\t5\t73491.5\t34726.5\t687\t319\t30\t9\t3215.0\t1180.0\n25-29\t5\t72805.5\t34126.0\t1404\t683\t27\t4\t3526.0\t1173.0\n30-34\t5\t75691.5\t36509.0\t2923\t1414\t29\t11\t3035.0\t1200.0\n35-39\t5\t81365.0\t39796.5\t2659\t1278\t53\t21\t2146.0\t892.0\n40-44\t5\t93119.5\t45705.0\t793\t392\t79\t27\t1939.0\t808.0\n45-49\t5\t111157.0\t54380.5\t87\t37\t162\t58\t1303.0\t594.0\n50-54\t5\t109745.5\t53785.0\t4\t2\t224\t74\t887.0\t416.0\n55-59\t5\t102467.5\t50970.5\t0\t0\t354\t133\t446.0\t269.0\n60-64\t5\t95775.5\t48113.0\t0\t0\t521\t175\t267.0\t164.0\n65-69\t5\t83995.5\t43103.0\t0\t0\t740\t256\t220.0\t146.0\n70-74\t5\t68155.0\t36162.5\t0\t0\t913\t308\t209.0\t142.0\n75-79\t5\t59952.5\t33145.5\t0\t0\t1415\t552\t119.0\t86.0\n80-84\t5\t45659.5\t26376.0\t0\t0\t1873\t838\t98.0\t65.0\n85-89\t5\t29279.0\t18314.5\t0\t0\t2550\t1339\t50.0\t31.0\n90-94\t5\t18762.5\t12664.0\t0\t0\t3057\t1895\t37.37338829824205\t22.981647885262696\n95+\t5\t5947.5\t4418.5\t0\t0\t1766\t1247\t11.626611701757954\t8.018352114737304\n'}, 'Comarca': {'2021-2024 · Intercensal': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t222.125\t108.125\t0.0\t0.0\t1.0\t0.5\t5.7567207695\t2.6800698945\n1-4\t4\t1034.875\t503.375\t0.0\t0.0\t0.25\t0.0\t23.0268830781\t10.7202795782\n5-9\t5\t1626.625\t787.75\t0.0\t0.0\t0.0\t0.0\t32.4008698681\t15.2485929658\n10-14\t5\t1882.125\t918.125\t0.0\t0.0\t0.0\t0.0\t30.4656218754\t13.7788772172\n15-19\t5\t1958.0\t937.0\t7.25\t3.0\t0.25\t0.25\t33.1254036384\t14.5613384085\n20-24\t5\t1999.625\t945.625\t22.25\t11.25\t1.25\t0.5\t43.4733057935\t19.6145114259\n25-29\t5\t1805.625\t840.75\t35.0\t18.5\t0.75\t0.5\t52.62725737\t24.335292142\n30-34\t5\t1944.0\t934.25\t74.75\t38.0\t0.75\t0.5\t50.0671516026\t22.6173376827\n35-39\t5\t2196.875\t1080.625\t60.5\t28.75\t1.25\t0.75\t42.2483649541\t19.7780405638\n40-44\t5\t2767.125\t1325.25\t16.5\t9.0\t2.25\t0.0\t29.9609234232\t14.715825384\n45-49\t5\t3101.25\t1469.125\t0.75\t0.5\t3.5\t0.75\t19.4115543206\t10.3400731786\n50-54\t5\t2904.25\t1409.375\t0.0\t0.0\t6.75\t2.0\t14.4473771312\t8.0794176244\n55-59\t5\t2976.0\t1477.125\t0.0\t0.0\t15.5\t5.0\t10.7436704718\t5.9930733491\n60-64\t5\t2765.25\t1352.75\t0.0\t0.0\t18.5\t6.0\t8.4948957033\t4.7872705853\n65-69\t5\t2280.0\t1114.25\t0.0\t0.0\t26.0\t7.0\t36.7319784513\t16.0428921569\n70-74\t5\t2073.125\t1056.25\t0.0\t0.0\t32.25\t8.25\t17.947633622\t9.0808823529\n75-79\t5\t1746.625\t953.875\t0.0\t0.0\t50.25\t23.5\t8.8497077938\t4.8351715686\n80-84\t5\t1332.0\t728.375\t0.0\t0.0\t63.5\t30.0\t2.5030116973\t1.7285539216\n85-89\t5\t978.375\t582.25\t0.0\t0.0\t96.75\t51.25\t1.4578467001\t1.4736519608\n90-94\t5\t488.25\t314.75\t0.0\t0.0\t107.75\t66.25\t-0.3364446656\t-0.3005236185\n95+\t10\t132.875\t93.875\t0.0\t0.0\t37.75\t26.5\t-0.4037335988\t-0.3606283422\n'}, 'Utiel': {'2021-2024 · Intercensal': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t66.375\t32.0\t0.0\t0.0\t0.5\t0.25\t1.8594671058\t0.9329936152\n1-4\t4\t317.875\t153.375\t0.0\t0.0\t0.25\t0.0\t7.4378684231\t3.7319744607\n5-9\t5\t500.875\t240.0\t0.0\t0.0\t0.0\t0.0\t10.4734580334\t5.3083838994\n10-14\t5\t549.875\t264.625\t0.0\t0.0\t0.0\t0.0\t9.8216304048\t4.7967422394\n15-19\t5\t558.875\t258.875\t3.0\t1.5\t0.0\t0.0\t10.6593415657\t5.0691348726\n20-24\t5\t578.625\t275.5\t6.75\t4.0\t0.25\t0.0\t14.0128712039\t6.8282599503\n25-29\t5\t521.625\t248.125\t9.75\t5.25\t0.0\t0.0\t16.9912459856\t8.4716716672\n30-34\t5\t544.0\t275.125\t22.5\t12.75\t0.25\t0.25\t16.1395892892\t7.8736124356\n35-39\t5\t684.625\t335.0\t19.5\t7.25\t0.0\t0.0\t13.6516887441\t6.8851881826\n40-44\t5\t877.125\t429.875\t4.75\t3.0\t0.75\t0.0\t9.7136796847\t5.1229153214\n45-49\t5\t947.5\t450.375\t0.5\t0.25\t0.25\t0.0\t6.33131579\t3.5996159188\n50-54\t5\t858.0\t418.0\t0.0\t0.0\t1.25\t0.5\t4.7302170103\t2.8126300263\n55-59\t5\t906.0\t455.5\t0.0\t0.0\t6.0\t1.75\t3.5168756774\t2.0863258758\n60-64\t5\t832.375\t414.0\t0.0\t0.0\t3.75\t1.75\t2.7830374559\t1.6665583608\n65-69\t5\t695.0\t354.0\t0.0\t0.0\t8.5\t2.75\t11.815013011\t5.5848976109\n70-74\t5\t628.25\t325.25\t0.0\t0.0\t10.25\t3.75\t5.8313122558\t3.1612627986\n75-79\t5\t570.5\t310.125\t0.0\t0.0\t19.25\t8.25\t2.8921331861\t1.6832337884\n80-84\t5\t408.75\t229.75\t0.0\t0.0\t19.25\t8.25\t0.8349620227\t0.6017491468\n85-89\t5\t319.125\t195.375\t0.0\t0.0\t31.0\t16.0\t0.5082524989\t0.5130119454\n90-94\t5\t166.875\t113.5\t0.0\t0.0\t35.0\t22.5\t-0.1154360674\t-0.1046191437\n95+\t10\t43.125\t31.875\t0.0\t0.0\t12.25\t9.25\t-0.1385232809\t-0.1255429724\n'}}

PLANTILLA_INICIAL = PLANTILLAS["Aragón"]["2025 · Intercensal"]

COLUMNAS_REQUERIDAS = [
    'EDADES', 'Amplitud', 'Pob_Total', 'Pob_Mujeres',
    'Nacimientos_Total', 'Nacimientos_Mujeres',
    'Defunciones_Total', 'Defunciones_Mujeres',
    'Migraciones_Total', 'Migraciones_Mujeres'
]


def leer_texto_tabulado(texto):
    df = pd.read_csv(StringIO(texto.strip()), sep='\t')
    return normalizar_dataframe(df)


def normalizar_dataframe(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    faltan = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltan:
        raise ValueError('Faltan columnas obligatorias: ' + ', '.join(faltan))

    df = df[COLUMNAS_REQUERIDAS]
    df['EDADES'] = df['EDADES'].astype(str).str.strip()

    numericas = [c for c in COLUMNAS_REQUERIDAS if c != 'EDADES']
    for col in numericas:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    edades = df['EDADES'].tolist()
    if len(edades) < 4 or edades[:2] != ['0', '1-4'] or not re.fullmatch(r'\d+\+', edades[-1]):
        raise ValueError('Se requiere 0, 1-4, grupos quinquenales y un grupo final abierto (por ejemplo 85+ o 100+).')
    for i, edad in enumerate(edades[2:-1], start=1):
        if edad != f'{5*i}-{5*i+4}':
            raise ValueError(f'Intervalo inesperado: {edad}. Los grupos deben ser consecutivos.')
    if int(edades[-1][:-1]) != 5*(len(edades)-2):
        raise ValueError('El grupo abierto debe continuar el último intervalo cerrado.')
    if list(df['Amplitud'].iloc[:-1]) != [1, 4] + [5]*(len(edades)-3) or df['Amplitud'].iloc[-1] <= 0:
        raise ValueError('Amplitudes incompatibles con los grupos de edad.')
    return df


def leer_archivo(nombre, contenido):
    if nombre.lower().endswith('.xlsx'):
        return normalizar_dataframe(pd.read_excel(BytesIO(contenido)))
    try:
        texto = contenido.decode('utf-8-sig')
    except UnicodeDecodeError:
        texto = contenido.decode('cp1252')
    for separador in ('\t', ';', ','):
        df = pd.read_csv(StringIO(texto), sep=separador)
        if set(COLUMNAS_REQUERIDAS).issubset(str(c).strip() for c in df.columns):
            return normalizar_dataframe(df)
    raise ValueError('No se reconocen las diez columnas obligatorias (CSV/TSV).')


def descargar_csv(df):
    return df.to_csv(sep='\t', index=False).encode('utf-8')


# =========================================================
# APP STREAMLIT
# =========================================================
st.set_page_config(
    page_title='Demos_pro',
    page_icon='📊',
    layout='wide'
)

st.title('📊 Demos Pro')
st.caption('Análisis demográfico, tablas de vida y proyección por sexo')

st.caption("Desarrollado por Jesús Platero")

if 'texto_datos' not in st.session_state:
    st.session_state.texto_datos = PLANTILLA_INICIAL
if 'datos_df' not in st.session_state:
    st.session_state.datos_df = None
if 'nombre_dataset' not in st.session_state:
    st.session_state.nombre_dataset = 'Sin datos aplicados'
if 'editor_area' not in st.session_state:
    st.session_state.editor_area = st.session_state.texto_datos

with st.sidebar:
    st.header('Datos')

    territorio = st.selectbox('Territorio', list(PLANTILLAS), format_func=lambda t: 'La Plana de Utiel-Requena' if t == 'Comarca' else t)
    plantilla = next(iter(PLANTILLAS[territorio]))
    st.caption(plantilla)
    if st.button('Cargar plantilla seleccionada'):
        nuevo_texto = PLANTILLAS[territorio][plantilla]
        st.session_state.texto_datos = nuevo_texto
        st.session_state.editor_area = nuevo_texto
        st.session_state.datos_df = None
        st.session_state.nombre_dataset = f'{territorio} · {plantilla}'
        st.rerun()

    archivo = st.file_uploader('Cargar CSV, TSV o Excel', type=['csv', 'tsv', 'xlsx'])
    if archivo is None:
        st.session_state.huella_archivo = None
    else:
        contenido = archivo.getvalue()
        huella = (archivo.name, hashlib.sha256(contenido).hexdigest())
        if huella != st.session_state.get('huella_archivo'):
            st.session_state.huella_archivo = huella
            try:
                df_archivo = leer_archivo(archivo.name, contenido)
                nuevo_texto = df_archivo.to_csv(sep='\t', index=False)
                st.session_state.texto_datos = nuevo_texto
                st.session_state.editor_area = nuevo_texto
                st.session_state.datos_df = df_archivo
                st.session_state.nombre_dataset = archivo.name
                st.success('Archivo cargado y aplicado correctamente.')
            except Exception as e:
                st.error(f'No se pudo cargar el archivo: {e}')

    st.divider()

    if st.button('Limpiar datos aplicados'):
        st.session_state.datos_df = None
        st.session_state.nombre_dataset = 'Sin datos aplicados'
        st.rerun()

    st.write(f'**Dataset:** {st.session_state.nombre_dataset}')

p_editor, p_indicadores, p_tablas, p_simulacion = st.tabs([
    '📝 Editor de datos',
    '📈 Indicadores',
    '📊 Tablas de vida',
    '🚀 Simulación'
])

def vaciar_editor():
    st.session_state.texto_datos = ''
    st.session_state.editor_area = ''
    st.session_state.datos_df = None
    st.session_state.nombre_dataset = 'Sin datos aplicados'


with p_editor:
    st.subheader('Editor de datos')
    st.write('Edita los datos en formato tabulado. Después pulsa **Aplicar datos**.')

    texto = st.text_area(
        'Datos tabulados',
        height=430,
        key='editor_area'
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        aplicar = st.button('✅ Aplicar datos', type='primary')
    with col2:
        st.button('🧹 Vaciar editor', on_click=vaciar_editor)

    if aplicar:
        try:
            df = leer_texto_tabulado(texto)
            st.session_state.texto_datos = texto
            st.session_state.datos_df = df
            if st.session_state.nombre_dataset in ['Sin datos aplicados', 'Plantilla cargada, pendiente de aplicar']:
                st.session_state.nombre_dataset = 'Datos aplicados desde editor'
            st.success('Datos aplicados correctamente.')
            st.dataframe(df, use_container_width=True)
        except Exception as e:
            st.error(f'Error al aplicar datos: {e}')

    if st.session_state.datos_df is not None:
        st.download_button(
            '⬇️ Descargar datos aplicados como CSV tabulado',
            data=descargar_csv(st.session_state.datos_df),
            file_name='datos_demograficos.tsv',
            mime='text/tab-separated-values'
        )

with p_indicadores:
    st.subheader('Indicadores demográficos')

    if st.session_state.datos_df is None:
        st.info('Carga o edita datos en la pestaña **Editor de datos** y pulsa **Aplicar datos**.')
    else:
        df = st.session_state.datos_df
        modelo = TablaVidaAragon(df)

        exT, exH, exM = modelo.calcular_esperanza_vida_directa()
        TBN, TBM, TMI, pop_h, pop_m, RM, mig, crec, TCN = modelo.indicadores_basicos()
        Ro, Tc, r, lam = modelo.calcular_indicadores_reproductivos()

        c1, c2, c3 = st.columns(3)
        c1.metric('Esperanza de vida total', f'{exT:.3f}')
        c2.metric('Hombres', f'{exH:.3f}')
        c3.metric('Mujeres', f'{exM:.3f}')

        c4, c5, c6 = st.columns(3)
        c4.metric('Población total', f'{df["Pob_Total"].sum():,.3f}'.rstrip("0").rstrip("."))
        c5.metric('Razón masculinidad', f'{RM:.2f}')
        c6.metric('Crecimiento natural', f'{crec:+,.3f}'.rstrip('0').rstrip('.'))

        for aviso in modelo.avisos_cierre.values():
            st.warning(aviso)

        st.markdown('### Tasas vitales')
        tasas = pd.DataFrame({
            'Indicador': ['TBN', 'TBM', 'TMI', 'TCN', 'Migración'],
            'Valor': [f'{TBN:.2f}‰', f'{TBM:.2f}‰', f'{TMI:.2f}‰', f'{TCN:.2f}‰', f'{mig:,.3f}'.rstrip('0').rstrip('.')]
        })
        st.dataframe(tasas, use_container_width=True, hide_index=True)

        st.markdown('### Indicadores reproductivos')
        rep = pd.DataFrame({
            'Indicador': ['Ro', 'Tc', 'r', 'λ'],
            'Valor': [f'{Ro:.4f}', f'{Tc:.2f}', f'{r:.6f}', f'{lam:.6f}']
        })
        st.dataframe(rep, use_container_width=True, hide_index=True)

with p_tablas:
    st.subheader('Tablas de vida')

    if st.session_state.datos_df is None:
        st.info('Carga o edita datos en la pestaña **Editor de datos** y pulsa **Aplicar datos**.')
    else:
        modelo = TablaVidaAragon(st.session_state.datos_df)
        sexo = st.selectbox('Selecciona tabla', ['total', 'hombres', 'mujeres'])
        tabla = modelo.calcular_tabla_vida_completa(sexo)
        exT, exH, exM = modelo.calcular_esperanza_vida_directa()
        ex = exT if sexo == 'total' else exH if sexo == 'hombres' else exM

        st.metric(f'Esperanza de vida ({sexo})', f'{ex:.3f}')
        if sexo in modelo.avisos_cierre:
            st.warning(modelo.avisos_cierre[sexo])
        st.dataframe(tabla, use_container_width=True, hide_index=True)

        st.download_button(
            f'⬇️ Descargar tabla {sexo}',
            data=descargar_csv(tabla),
            file_name=f'tabla_vida_{sexo}.tsv',
            mime='text/tab-separated-values'
        )

with p_simulacion:
    st.subheader('Simulación demográfica')
    st.caption('Para proyectar desde una fecha observada, selecciona una base de enero. Las proyecciones son aproximadas.')

    if st.session_state.datos_df is None:
        st.info('Carga o edita datos en la pestaña **Editor de datos** y pulsa **Aplicar datos**.')
    else:
        col1, col2 = st.columns(2)
        with col1:
            escenario = st.selectbox('Escenario migratorio', ['base', 'conservador', 'nulo', 'alto'])
        with col2:
            periodos = st.number_input('Periodos de 5 años', min_value=1, max_value=10, value=3, step=1)

        clave_proy = (hashlib.sha256(descargar_csv(st.session_state.datos_df)).hexdigest(), escenario, int(periodos))
        if st.button('🚀 Ejecutar proyección', type='primary'):
            st.session_state.clave_proy = clave_proy
        if st.session_state.get('clave_proy') == clave_proy:
            modelo = TablaVidaAragon(st.session_state.datos_df)
            proy = modelo.proyectar_poblacion_por_sexo(int(periodos), escenario)
            exT, exH, exM = modelo.calcular_esperanza_vida_directa()

            filas = []
            for i, total in enumerate(proy['total']):
                filas.append({
                    'Periodo': f'Año +{i * 5}',
                    'Población total': round(sum(total)),
                    'Hombres': round(sum(proy['hombres'][i])),
                    'Mujeres': round(sum(proy['mujeres'][i]))
                })

            df_proy = pd.DataFrame(filas)
            st.success(f'Proyección calculada. Esperanza de vida: total {exT:.2f}, hombres {exH:.2f}, mujeres {exM:.2f}.')
            st.dataframe(df_proy, use_container_width=True, hide_index=True)
            st.line_chart(df_proy.set_index('Periodo')[['Población total', 'Hombres', 'Mujeres']])

            st.download_button(
                '⬇️ Descargar proyección',
                data=descargar_csv(df_proy),
                file_name='proyeccion_demografica.tsv',
                mime='text/tab-separated-values'
            )
