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
            'Poblacion': tv['Poblacion'].round(0).astype(int),
            'Defunciones': tv['Defunciones'].round(0).astype(int),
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
PLANTILLA_2021 = """EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres
0\t1\t9163\t4521\t0\t0\t20\t10\t0\t0
1-4\t4\t43199\t20968\t0\t0\t4\t2\t653\t300
5-9\t5\t62483\t30445\t0\t0\t2\t1\t540\t260
10-14\t5\t67457\t32593\t1\t1\t3\t2\t513\t211
15-19\t5\t64510\t31163\t178\t90\t10\t5\t924\t385
20-24\t5\t64295\t30900\t644\t316\t22\t11\t1017\t482
25-29\t5\t67147\t32880\t1472\t719\t31\t16\t1197\t475
30-34\t5\t73941\t36254\t3023\t1464\t27\t14\t955\t419
35-39\t5\t86080\t42181\t2805\t1404\t51\t26\t738\t397
40-44\t5\t106596\t51975\t904\t446\t79\t40\t568\t293
45-49\t5\t108719\t52896\t65\t32\t161\t81\t412\t245
50-54\t5\t103010\t50818\t3\t1\t271\t136\t238\t183
55-59\t5\t97735\t48444\t0\t0\t443\t222\t239\t114
60-64\t5\t88007\t44487\t0\t0\t609\t305\t156\t106
65-69\t5\t72719\t37663\t0\t0\t793\t397\t65\t37
70-74\t5\t65355\t34790\t0\t0\t1207\t604\t66\t31
75-79\t5\t54118\t29826\t0\t0\t1576\t788\t60\t44
80-84\t5\t40289\t23660\t0\t0\t2308\t1154\t53\t37
85+\t15\t57115\t37211\t0\t0\t9094\t4547\t77\t46"""

PLANTILLA_2024 = """EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres
0\t1\t8785\t4324\t0\t0\t18\t4\t0\t0
1-4\t4\t39091\t19049\t0\t0\t6\t2\t801\t365
5-9\t5\t60194\t29202\t0\t0\t4\t1\t889\t399
10-14\t5\t67639\t32921\t2\t0\t11\t4\t1041\t503
15-19\t5\t70367\t33677\t129\t69\t11\t3\t1537\t610
20-24\t5\t69415\t33173\t675\t326\t17\t7\t1738\t737
25-29\t5\t69111\t33175\t1435\t732\t27\t5\t1911\t797
30-34\t5\t73292\t35859\t2818\t1357\t25\t4\t2001\t919
35-39\t5\t81344\t40161\t2693\t1326\t41\t10\t1531\t733
40-44\t5\t96569\t47639\t837\t439\t77\t26\t1157\t568
45-49\t5\t111886\t54503\t74\t30\t149\t50\t900\t497
50-54\t5\t106671\t52407\t6\t2\t227\t85\t730\t421
55-59\t5\t101437\t50560\t0\t0\t384\t120\t400\t209
60-64\t5\t93155\t46960\t0\t0\t568\t191\t217\t152
65-69\t5\t79536\t40898\t0\t0\t763\t258\t208\t108
70-74\t5\t66744\t35515\t0\t0\t905\t316\t143\t89
75-79\t5\t59074\t32602\t0\t0\t1396\t511\t119\t77
80-84\t5\t41873\t24382\t0\t0\t1740\t740\t32\t44
85+\t15\t55408\t36309\t0\t0\t7488\t4508\t62\t47"""

PLANTILLA_2026 = 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t8787\t4239\t0\t0\t22\t8\t0\t0\n1-4\t4\t38021\t18461\t0\t0\t4\t3\t1031\t507\n5-9\t5\t57099\t27851\t0\t0\t2\t0\t1260\t613\n10-14\t5\t68418\t33230\t2\t2\t4\t0\t1551\t739\n15-19\t5\t74255\t35434\t149\t68\t16\t5\t2397\t998\n20-24\t5\t74961\t35301\t687\t319\t30\t9\t3215\t1180\n25-29\t5\t74638\t34694\t1404\t683\t27\t4\t3526\t1173\n30-34\t5\t76842\t36881\t2923\t1414\t29\t11\t3035\t1200\n35-39\t5\t81528\t39705\t2659\t1278\t53\t21\t2146\t892\n40-44\t5\t92164\t45161\t793\t392\t79\t27\t1939\t808\n45-49\t5\t110721\t54201\t87\t37\t162\t58\t1303\t594\n50-54\t5\t110914\t54333\t4\t2\t224\t74\t887\t416\n55-59\t5\t103288\t51338\t0\t0\t354\t133\t446\t269\n60-64\t5\t96430\t48347\t0\t0\t521\t175\t267\t164\n65-69\t5\t85317\t43826\t0\t0\t740\t256\t220\t146\n70-74\t5\t69153\t36674\t0\t0\t913\t308\t209\t142\n75-79\t5\t59964\t33125\t0\t0\t1415\t552\t119\t86\n80-84\t5\t46281\t26711\t0\t0\t1873\t838\t98\t65\n85+\t15\t54365\t35586\t0\t0\t7373\t4481\t99\t62'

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
    st.session_state.texto_datos = PLANTILLA_2026
if 'datos_df' not in st.session_state:
    st.session_state.datos_df = None
if 'nombre_dataset' not in st.session_state:
    st.session_state.nombre_dataset = 'Sin datos aplicados'
if 'editor_area' not in st.session_state:
    st.session_state.editor_area = st.session_state.texto_datos

with st.sidebar:
    st.header('Datos')

    plantilla = st.radio(
        'Plantilla inicial',
        ['Aragón 2026', 'Aragón 2024', 'Aragón 2021'],
        horizontal=False
    )

    if st.button('Cargar plantilla seleccionada'):
        nuevo_texto = {'Aragón 2026': PLANTILLA_2026, 'Aragón 2024': PLANTILLA_2024, 'Aragón 2021': PLANTILLA_2021}[plantilla]
        st.session_state.texto_datos = nuevo_texto
        st.session_state.editor_area = nuevo_texto
        st.session_state.datos_df = None
        st.session_state.nombre_dataset = 'Plantilla cargada, pendiente de aplicar'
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
        c4.metric('Población total', f'{int(df["Pob_Total"].sum()):,}')
        c5.metric('Razón masculinidad', f'{RM:.2f}')
        c6.metric('Crecimiento natural', f'{int(crec):+,}')

        for aviso in modelo.avisos_cierre.values():
            st.warning(aviso)

        st.markdown('### Tasas vitales')
        tasas = pd.DataFrame({
            'Indicador': ['TBN', 'TBM', 'TMI', 'TCN', 'Migración'],
            'Valor': [f'{TBN:.2f}‰', f'{TBM:.2f}‰', f'{TMI:.2f}‰', f'{TCN:.2f}‰', f'{int(mig):,}']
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
