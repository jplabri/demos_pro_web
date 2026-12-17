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
PLANTILLAS = {'Aragón': {'2025 · Intercensal': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t8717.5\t4181.5\t0\t0\t22\t8\t0.0\t0.0\n1-4\t4\t38214.0\t18655.5\t0\t0\t4\t3\t1031.0\t507.0\n5-9\t5\t58094.0\t28288.5\t0\t0\t2\t0\t1260.0\t613.0\n10-14\t5\t68286.5\t33167.5\t2\t2\t4\t0\t1551.0\t739.0\n15-19\t5\t73201.5\t34877.0\t149\t68\t16\t5\t2397.0\t998.0\n20-24\t5\t73491.5\t34726.5\t687\t319\t30\t9\t3215.0\t1180.0\n25-29\t5\t72805.5\t34126.0\t1404\t683\t27\t4\t3526.0\t1173.0\n30-34\t5\t75691.5\t36509.0\t2923\t1414\t29\t11\t3035.0\t1200.0\n35-39\t5\t81365.0\t39796.5\t2659\t1278\t53\t21\t2146.0\t892.0\n40-44\t5\t93119.5\t45705.0\t793\t392\t79\t27\t1939.0\t808.0\n45-49\t5\t111157.0\t54380.5\t87\t37\t162\t58\t1303.0\t594.0\n50-54\t5\t109745.5\t53785.0\t4\t2\t224\t74\t887.0\t416.0\n55-59\t5\t102467.5\t50970.5\t0\t0\t354\t133\t446.0\t269.0\n60-64\t5\t95775.5\t48113.0\t0\t0\t521\t175\t267.0\t164.0\n65-69\t5\t83995.5\t43103.0\t0\t0\t740\t256\t220.0\t146.0\n70-74\t5\t68155.0\t36162.5\t0\t0\t913\t308\t209.0\t142.0\n75-79\t5\t59952.5\t33145.5\t0\t0\t1415\t552\t119.0\t86.0\n80-84\t5\t45659.5\t26376.0\t0\t0\t1873\t838\t98.0\t65.0\n85-89\t5\t29279.0\t18314.5\t0\t0\t2550\t1339\t50.0\t31.0\n90-94\t5\t18762.5\t12664.0\t0\t0\t3057\t1895\t37.37338829824205\t22.981647885262696\n95+\t5\t5947.5\t4418.5\t0\t0\t1766\t1247\t11.626611701757954\t8.018352114737304\n'}, 'España': {'2025 · Intercensal · Residentes': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t320834.5\t155784.0\t0\t0\t835\t374\t5366.695094743645\t2620.632499457377\n1-4\t4\t1380506.0\t671217.5\t0\t0\t215\t107\t23092.304905256355\t11291.367500542623\n5-9\t5\t2113323.5\t1028033.0\t0\t0\t140\t62\t34997.0\t17055.0\n10-14\t5\t2476376.0\t1201275.5\t60\t25\t198\t89\t41300.0\t19583.0\n15-19\t5\t2719861.0\t1309995.5\t5396\t2636\t478\t154\t68106.0\t28606.0\n20-24\t5\t2732807.0\t1319466.5\t25495\t12283\t665\t193\t87656.0\t37730.0\n25-29\t5\t2743463.5\t1333438.0\t55841\t27214\t768\t184\t92072.0\t38404.0\n30-34\t5\t2891431.5\t1420299.0\t106336\t51609\t1004\t327\t75603.0\t33243.0\n35-39\t5\t3067732.5\t1528887.5\t95292\t46009\t1676\t604\t60666.0\t27794.0\n40-44\t5\t3502859.0\t1754645.0\t29656\t14536\t2868\t1023\t43644.0\t21292.0\n45-49\t5\t4070650.5\t2026479.0\t3297\t1615\t5313\t1902\t28525.0\t15831.0\n50-54\t5\t3981953.0\t1988387.0\t311\t142\t8846\t3138\t19241.0\t11841.0\n55-59\t5\t3698872.5\t1874141.0\t0\t0\t13995\t4694\t13048.0\t8345.0\n60-64\t5\t3364239.5\t1732527.0\t0\t0\t20725\t6928\t10927.0\t6713.0\n65-69\t5\t2890484.5\t1515513.0\t0\t0\t27529\t9407\t8503.0\t4872.0\n70-74\t5\t2332602.0\t1252068.0\t0\t0\t34516\t12336\t3337.0\t2254.0\n75-79\t5\t2008902.0\t1118523.5\t0\t0\t48473\t19208\t574.0\t418.0\n80-84\t5\t1480566.5\t863338.5\t0\t0\t64193\t29071\t-874.0\t-355.0\n85-89\t5\t914270.5\t577065.0\t0\t0\t79370\t43251\t-1225.0\t-736.0\n90-94\t5\t522307.0\t356613.0\t0\t0\t84306\t52919\t-1364.030297240191\t-1015.9999727466169\n95+\t5\t159417.0\t120392.0\t0\t0\t46290\t33685\t-424.969702759809\t-343.0000272533831\n'}, 'Comarca': {'2024 · Intercensal · Bayesiano V3.1': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t210.0\t100.5\t0.0\t0.0\t0.7315868383142194\t0.3215727080766786\t5.337411938934741\t2.731902873169026\n1-4\t4\t993.5\t480.0\t0.0\t0.0\t0.1666261667066622\t0.08999817606074924\t21.349647755738964\t10.927611492676103\n5-9\t5\t1582.5\t783.0\t0.0\t0.0\t0.1511048099890317\t0.061071924486600246\t30.069172419328186\t15.54350318247695\n10-14\t5\t1902.0\t921.0\t0.0\t0.0\t0.19379695090253493\t0.11155041016537917\t28.176789000351775\t14.045362897190712\n15-19\t5\t2007.5\t956.5\t5.156938286973675\t2.590351489770187\t0.3858767671703336\t0.12720132775559914\t30.564220886575526\t14.84295701249992\n20-24\t5\t2107.5\t997.5\t22.5951860400676\t11.349655660679117\t0.619819251626742\t0.19442964259242712\t40.1990457979326\t19.993859200906034\n25-29\t5\t1837.0\t841.0\t34.99367787554602\t17.577469531956297\t0.5884118156640711\t0.14070137347696526\t48.76542602307998\t24.805940567903757\n30-34\t5\t1955.5\t930.0\t70.88926181379162\t35.60797021983082\t0.813820792205089\t0.28623054218816635\t46.30105727611869\t23.054760595749272\n35-39\t5\t2144.5\t1054.0\t58.32661517436099\t29.297700709702067\t1.1322019588373586\t0.3573797262751686\t39.18989048151758\t20.16055101833915\n40-44\t5\t2615.0\t1280.5\t17.38584017106125\t8.732979625095282\t2.2638551972309817\t0.6446080215899552\t27.910977303936086\t15.00043179076679\n45-49\t5\t3189.0\t1528.0\t2.42786059684144\t1.2195244472613687\t4.625208855056464\t1.6335451733400221\t18.222375027856383\t10.5400518407708\n50-54\t5\t2949.0\t1419.0\t0.0\t0.0\t7.196498741863051\t2.436062548328292\t13.628479199163138\t8.235674848124008\n55-59\t5\t3010.5\t1499.0\t0.0\t0.0\t12.684862208382736\t4.163698653318408\t10.132096507768463\t6.108980342191629\n60-64\t5\t2883.0\t1421.5\t0.0\t0.0\t19.138263195177757\t6.134405768918047\t8.0197164592152\t4.879857160899099\n65-69\t5\t2408.0\t1170.0\t0.0\t0.0\t24.52789003504421\t7.675052846276729\t33.874034859512534\t16.35316424635839\n70-74\t5\t2092.5\t1069.0\t0.0\t0.0\t32.72768566899379\t11.11149899964349\t16.76545261247108\t9.256508063976446\n75-79\t5\t1784.5\t956.5\t0.0\t0.0\t46.229267429865644\t17.572834743442904\t8.328456241929846\t4.928684556871668\n80-84\t5\t1429.5\t793.5\t0.0\t0.0\t65.92182707484456\t29.292406095251327\t2.4178458965243936\t1.7619844297218321\n85-89\t5\t887.0\t519.5\t0.0\t0.0\t82.77613043766684\t42.21862888857891\t1.4887676965233005\t1.5021526244172303\n90-94\t5\t515.5\t329.5\t0.0\t0.0\t94.1176978107348\t55.306049086424316\t-0.33675608385384564\t-0.3063357931858233\n95+\t5\t133.5\t93.0\t0.0\t0.0\t39.53474753276743\t26.53714429856301\t-0.4041073006246148\t-0.367602951822988\n', '2024 · Intercensal · Observada': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t210.0\t100.5\t0\t0\t2\t1\t5.337411938934741\t2.731902873169026\n1-4\t4\t993.5\t480.0\t0\t0\t1\t0\t21.349647755738964\t10.927611492676103\n5-9\t5\t1582.5\t783.0\t0\t0\t0\t0\t30.069172419328186\t15.54350318247695\n10-14\t5\t1902.0\t921.0\t0\t0\t0\t0\t28.176789000351775\t14.045362897190712\n15-19\t5\t2007.5\t956.5\t3\t1\t0\t0\t30.564220886575526\t14.84295701249992\n20-24\t5\t2107.5\t997.5\t28\t17\t1\t0\t40.1990457979326\t19.993859200906034\n25-29\t5\t1837.0\t841.0\t34\t15\t1\t0\t48.76542602307998\t24.805940567903757\n30-34\t5\t1955.5\t930.0\t65\t39\t1\t1\t46.30105727611869\t23.054760595749272\n35-39\t5\t2144.5\t1054.0\t59\t23\t0\t0\t39.18989048151758\t20.16055101833915\n40-44\t5\t2615.0\t1280.5\t12\t6\t2\t0\t27.910977303936086\t15.00043179076679\n45-49\t5\t3189.0\t1528.0\t0\t0\t4\t0\t18.222375027856383\t10.5400518407708\n50-54\t5\t2949.0\t1419.0\t0\t0\t5\t2\t13.628479199163138\t8.235674848124008\n55-59\t5\t3010.5\t1499.0\t0\t0\t20\t2\t10.132096507768463\t6.108980342191629\n60-64\t5\t2883.0\t1421.5\t0\t0\t15\t6\t8.0197164592152\t4.879857160899099\n65-69\t5\t2408.0\t1170.0\t0\t0\t31\t9\t33.874034859512534\t16.35316424635839\n70-74\t5\t2092.5\t1069.0\t0\t0\t27\t7\t16.76545261247108\t9.256508063976446\n75-79\t5\t1784.5\t956.5\t0\t0\t55\t28\t8.328456241929846\t4.928684556871668\n80-84\t5\t1429.5\t793.5\t0\t0\t61\t22\t2.4178458965243936\t1.7619844297218321\n85-89\t5\t887.0\t519.5\t0\t0\t94\t51\t1.4887676965233005\t1.5021526244172303\n90-94\t5\t515.5\t329.5\t0\t0\t101\t55\t-0.33675608385384564\t-0.3063357931858233\n95+\t5\t133.5\t93.0\t0\t0\t41\t31\t-0.4041073006246148\t-0.367602951822988\n'}, 'Utiel': {'2024 · Intercensal · Bayesiano V3.1': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t66.5\t30.0\t0.0\t0.0\t0.232728342230234\t0.09536189319517874\t1.2164565497116686\t0.6219957434447334\n1-4\t4\t291.5\t142.0\t0.0\t0.0\t0.04891465387908868\t0.02647149478105802\t4.8658261988466744\t2.4879829737789336\n5-9\t5\t507.0\t244.5\t0.0\t0.0\t0.048691436123948426\t0.018967341516359343\t6.853031600222621\t3.5389225995818046\n10-14\t5\t556.0\t261.0\t0.0\t0.0\t0.056242813646717627\t0.031379220783099925\t6.421988484135864\t3.197828159628242\n15-19\t5\t565.5\t268.0\t1.401094278281933\t0.7136659994245051\t0.10924751789145162\t0.03551306906338623\t6.966313549748443\t3.3794232483816784\n20-24\t5\t604.0\t290.0\t6.490831991789353\t3.3061915763421426\t0.17670377943474608\t0.05605464100600567\t9.162094514090988\t4.5521733002062845\n25-29\t5\t529.0\t245.5\t10.2919696911591\t5.242351602987407\t0.16868269720056445\t0.04073594732545129\t11.114265657040832\t5.6477811114423755\n30-34\t5\t543.0\t271.0\t20.91150508934442\t10.651553154123\t0.22352643646652\t0.08294586737762033\t10.552841675404627\t5.249074957067916\n35-39\t5\t637.0\t314.0\t18.06035324877744\t9.199281055557048\t0.33624241868435184\t0.10576692522569796\t8.931770866570163\t4.590125455068289\n40-44\t5\t826.0\t411.0\t5.871225293679078\t2.990586666443276\t0.7125586418427021\t0.20582528835241837\t6.360886779569224\t3.41527688093351\n45-49\t5\t1007.5\t484.5\t0.8488773049174558\t0.4323869418306142\t1.4613089504918135\t0.5156606098470066\t4.152507003137464\t2.3997439458897816\n50-54\t5\t865.0\t418.5\t0.0\t0.0\t2.11324740728281\t0.7148404308588515\t3.105483793388757\t1.8750866841710911\n55-59\t5\t899.0\t462.0\t0.0\t0.0\t3.7581358743689517\t1.2762169263493885\t2.308779353030907\t1.3908839171954157\n60-64\t5\t885.0\t442.0\t0.0\t0.0\t5.845866184307889\t1.8914057226634216\t1.8274145723187818\t1.1110389071689915\n65-69\t5\t720.5\t356.5\t0.0\t0.0\t7.311636777627635\t2.325528137932612\t7.7207452623857495\t3.723265073947667\n70-74\t5\t627.0\t330.0\t0.0\t0.0\t9.792737493432128\t3.4369643499354736\t3.8207143274681004\t2.1075085324232083\n75-79\t5\t570.5\t310.5\t0.0\t0.0\t14.779326494355118\t5.70080617483474\t1.8978319229972744\t1.122155858930603\n80-84\t5\t459.0\t255.0\t0.0\t0.0\t21.33927362196039\t9.433181015071764\t0.5508043936623382\t0.4011660978384528\n85-89\t5\t275.5\t168.0\t0.0\t0.0\t25.546725175718365\t13.60770534859161\t0.33895412082307835\t0.34200796359499436\n90-94\t5\t174.5\t115.5\t0.0\t0.0\t30.716484039280495\t18.702714121666574\t-0.07668664752434116\t-0.06974609576998655\n95+\t5\t41.0\t31.5\t0.0\t0.0\t12.099757021960436\t9.01389448715633\t-0.0920239770292094\t-0.08369531492398387\n', '2024 · Intercensal · Observada': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\n0\t1\t66.5\t30.0\t0\t0\t1\t1\t1.2164565497116686\t0.6219957434447334\n1-4\t4\t291.5\t142.0\t0\t0\t1\t0\t4.8658261988466744\t2.4879829737789336\n5-9\t5\t507.0\t244.5\t0\t0\t0\t0\t6.853031600222621\t3.5389225995818046\n10-14\t5\t556.0\t261.0\t0\t0\t0\t0\t6.421988484135864\t3.197828159628242\n15-19\t5\t565.5\t268.0\t1\t0\t0\t0\t6.966313549748443\t3.3794232483816784\n20-24\t5\t604.0\t290.0\t9\t7\t0\t0\t9.162094514090988\t4.5521733002062845\n25-29\t5\t529.0\t245.5\t4\t2\t0\t0\t11.114265657040832\t5.6477811114423755\n30-34\t5\t543.0\t271.0\t15\t12\t1\t1\t10.552841675404627\t5.249074957067916\n35-39\t5\t637.0\t314.0\t23\t9\t0\t0\t8.931770866570163\t4.590125455068289\n40-44\t5\t826.0\t411.0\t6\t3\t1\t0\t6.360886779569224\t3.41527688093351\n45-49\t5\t1007.5\t484.5\t0\t0\t0\t0\t4.152507003137464\t2.3997439458897816\n50-54\t5\t865.0\t418.5\t0\t0\t1\t1\t3.105483793388757\t1.8750866841710911\n55-59\t5\t899.0\t462.0\t0\t0\t9\t0\t2.308779353030907\t1.3908839171954157\n60-64\t5\t885.0\t442.0\t0\t0\t4\t1\t1.8274145723187818\t1.1110389071689915\n65-69\t5\t720.5\t356.5\t0\t0\t13\t5\t7.7207452623857495\t3.723265073947667\n70-74\t5\t627.0\t330.0\t0\t0\t8\t3\t3.8207143274681004\t2.1075085324232083\n75-79\t5\t570.5\t310.5\t0\t0\t21\t9\t1.8978319229972744\t1.122155858930603\n80-84\t5\t459.0\t255.0\t0\t0\t21\t8\t0.5508043936623382\t0.4011660978384528\n85-89\t5\t275.5\t168.0\t0\t0\t27\t14\t0.33895412082307835\t0.34200796359499436\n90-94\t5\t174.5\t115.5\t0\t0\t39\t23\t-0.07668664752434116\t-0.06974609576998655\n95+\t5\t41.0\t31.5\t0\t0\t14\t11\t-0.0920239770292094\t-0.08369531492398387\n'}}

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
    opciones = list(PLANTILLAS[territorio])
    if len(opciones) > 1:
        plantilla = st.radio("Base demográfica", opciones, index=0, key=f"base_{territorio}")
    else:
        plantilla = opciones[0]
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

p_editor, p_indicadores, p_tablas, p_simulacion, p_metodologia = st.tabs([
    '📝 Editor de datos',
    '📈 Indicadores',
    '📊 Tablas de vida',
    '🚀 Simulación',
    '📖 Metodología'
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
    st.caption('Para proyectar desde una fecha observada, carga una base de enero. Las proyecciones son aproximadas.')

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


with p_metodologia:
    st.subheader("Notas metodológicas")
    st.markdown("### Datos de partida\n\nDemos Pro permite analizar la estructura demográfica de una población, calcular sus indicadores vitales, construir tablas de vida y simular su evolución futura bajo diferentes supuestos.\n\nLa aplicación incorpora datos de Aragón y España correspondientes a 2025 y de La Plana de Utiel-Requena y Utiel correspondientes a 2024. Las fuentes estadísticas son el Instituto Nacional de Estadística (INE) y el Institut Valencià d'Estadística (IVE).\n\nPara el cálculo de los indicadores anuales se utiliza la media de las poblaciones a 1 de enero de dos años consecutivos, como aproximación a la población expuesta durante el año. Los datos se organizan por sexo y grupos de edad, distinguiendo los menores de un año, el grupo de 1 a 4 años y los sucesivos intervalos quinquenales, con un grupo final abierto de 95 años y más en las tablas incorporadas.\n\nCuando no se dispone de información migratoria con el suficiente detalle por edad, se estima su distribución a partir de los perfiles disponibles, respetando los saldos anuales registrados por sexo.\n\n### Datos observados y estimados\n\nEn poblaciones pequeñas, un reducido número de nacimientos o defunciones puede provocar importantes oscilaciones de los indicadores demográficos de un año a otro, sin que necesariamente se hayan producido cambios sustanciales en las condiciones de mortalidad o fecundidad.\n\nPor este motivo, para La Plana de Utiel-Requena y Utiel se ofrecen dos bases alternativas: una con los acontecimientos observados y otra con estimaciones de mortalidad y fecundidad obtenidas mediante un modelo estadístico bayesiano.\n\nEste procedimiento combina la información demográfica de cada territorio durante el periodo 2021-2024 con los patrones de mortalidad y fecundidad del conjunto de la Comunitat Valenciana. Su finalidad es reducir la variabilidad aleatoria y obtener estimaciones más estables, teniendo en cuenta las particularidades de cada territorio.\n\nLos datos observados describen lo ocurrido durante el año, mientras que los estimados permiten aproximarnos al régimen demográfico subyacente. Ambas bases mantienen la misma población de referencia y el mismo saldo migratorio.\n\n### Indicadores demográficos\n\nLas tasas brutas de natalidad y mortalidad expresan el número de nacimientos y defunciones por cada mil habitantes. Su diferencia constituye la tasa de crecimiento natural. La tasa de mortalidad infantil expresa las defunciones de menores de un año por cada mil nacimientos del periodo.\n\nLa esperanza de vida se obtiene mediante tablas de mortalidad que aplican las tasas específicas por edad a una generación hipotética de 100.000 personas. Expresa los años que viviría, por término medio, una persona si durante toda su vida estuviera sometida a las condiciones de mortalidad del periodo analizado. No constituye una predicción de la duración efectiva de su vida.\n\nLa aplicación proporciona también los siguientes indicadores reproductivos:\n\n- **Tasa neta de reproducción (Ro):** número medio de hijas por mujer, teniendo en cuenta la fecundidad y la supervivencia femenina. Un valor inferior a uno indica que no se alcanza el reemplazo generacional.\n- **Tiempo medio de generación (Tc):** aproxima la edad media a la que se produce la reproducción femenina, teniendo en cuenta la supervivencia.\n- **Tasa intrínseca de crecimiento (r):** aproxima el ritmo anual de crecimiento o disminución natural de la población a largo plazo.\n- **Factor anual de crecimiento (λ):** expresa en forma de multiplicador la tasa intrínseca de crecimiento. Un valor inferior a uno indica disminución y uno superior a uno, crecimiento.\n\nEstos indicadores reproductivos se interpretan bajo el supuesto de que se mantienen las condiciones de mortalidad y fecundidad y en ausencia de migraciones.\n\n### Simulación y escenarios migratorios\n\nLas simulaciones se realizan por sexo y grupos de edad, en periodos de cinco años, manteniendo las condiciones de mortalidad y fecundidad de la base seleccionada.\n\n| Escenario | Saldo migratorio respecto al de referencia |\n| --- | ---: |\n| Base | 100 % |\n| Conservador | 50 % |\n| Nulo | 0 % |\n| Alto | 150 % |\n\nLos escenarios multiplican el perfil migratorio por edad y sexo de la base seleccionada por el factor correspondiente. No cambian el signo de los saldos, salvo en el escenario nulo. Por tanto, si el saldo de partida es negativo, el escenario alto intensifica las pérdidas de población.\n\n### Interpretación de los resultados\n\nLas simulaciones constituyen ejercicios aproximados de evolución demográfica bajo determinados supuestos, no predicciones sobre la población futura. Su finalidad es explorar las consecuencias que tendría la continuidad de las condiciones de mortalidad, fecundidad y migración consideradas.\n\nLa aplicación permite incorporar datos de otros territorios y periodos mediante archivos Excel, CSV o texto tabulado. Para simular la evolución de una población desde una fecha concreta, es preferible utilizar como punto de partida la población observada en esa fecha.\n\nLas estimaciones obtenidas mediante Demos Pro pueden presentar pequeñas diferencias respecto a los indicadores publicados por los organismos estadísticos oficiales, derivadas de los procedimientos de cálculo, la agrupación de edades, la determinación de las poblaciones de referencia y, en su caso, los métodos de estimación estadística empleados. Los contrastes realizados con los indicadores oficiales del INE y del IVE muestran un elevado grado de concordancia. No obstante, los resultados de la aplicación tienen una finalidad analítica y no pretenden sustituir a las estadísticas oficiales.\n")
