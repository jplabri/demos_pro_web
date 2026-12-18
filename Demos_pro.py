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

        df['Pob_Hombres'] = (df['Pob_Total'] - df['Pob_Mujeres']).clip(lower=0)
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
            else:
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
                        edades_medias.append((float(a) + float(b) + 1) / 2)

                Tc = sum(edades_medias[i] * lx.iloc[i] * fx[i] for i in range(len(fx))) / Ro
                r = np.log(Ro) / Tc
                lam = np.exp(r)
            else:
                Tc = np.nan
                r = np.nan
                lam = np.nan

            return Ro, Tc, r, lam
        except Exception:
            return np.nan, np.nan, np.nan, np.nan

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
        # Pasos anuales por edades simples aproximadas; salida quinquenal.
        df = self.df
        a = np.array([int(re.match(r'\d+', e).group()) for e in df.EDADES])
        limite = a[-1]
        if limite < 50:
            raise ValueError('La simulación requiere edades fértiles completas.')
        grupos = np.searchsorted(a, np.arange(limite+1), side='right')-1
        anchos = np.bincount(grupos)
        def expandir(v):
            return np.asarray(v, float)[grupos]/anchos[grupos]
        def agrupar(v):
            return np.bincount(grupos, weights=v, minlength=len(a)).tolist()
        t = df.get('Pob_Inicial_Total', df.Pob_Total)
        m = df.get('Pob_Inicial_Mujeres', df.Pob_Mujeres)
        h, m = expandir(t-m), expandir(m)
        proy = {'hombres':[agrupar(h)], 'mujeres':[agrupar(m)], 'total':[agrupar(h+m)]}
        f = {'base':1., 'conservador':.5, 'nulo':0., 'alto':1.5}[escenario]
        mh = expandir(df.Migraciones_Total-df.Migraciones_Mujeres)*f
        mm = expandir(df.Migraciones_Mujeres)*f
        def supervivencia(sexo):
            tv = self._tabla_vida_clasica(sexo)
            q = tv.qx.to_numpy().copy()
            cierre = np.flatnonzero(q==1)
            j = cierre[0] if len(cierre) else len(a)-1
            S = np.maximum(0,1-q)**(1/df.Amplitud.to_numpy())
            # Grupo abierto (o cierre adelantado): riesgo constante.
            S[j:] = np.exp(-tv.mx.iloc[j])
            if not np.isfinite(S).all():
                raise ValueError('Mortalidad insuficiente para simular.')
            return S[grupos]
        sh, sm = supervivencia('hombres'), supervivencia('mujeres')
        P = df.Pob_Mujeres.to_numpy(float)
        # Tasas por edad materna y sexo del recién nacido.
        bh = np.divide(df.Nacimientos_Total-df.Nacimientos_Mujeres,P,out=np.zeros(len(a)),where=P>0)[grupos]
        bm = np.divide(df.Nacimientos_Mujeres,P,out=np.zeros(len(a)),where=P>0)[grupos]
        def avanzar(x,S):
            y = np.zeros_like(x); y[1:] = x[:-1]*S[:-1]; y[-1] += x[-1]*S[-1]; return y
        self.ajuste_migratorio = 0.
        for year in range(1,5*periodos+1):
            nh,nm = avanzar(h,sh),avanzar(m,sm)
            exposicion = (m+nm)/2
            nh[0] = np.dot(exposicion,bh)*np.sqrt(sh[0])
            nm[0] = np.dot(exposicion,bm)*np.sqrt(sm[0])
            nh += mh; nm += mm
            self.ajuste_migratorio += float(-np.minimum(nh,0).sum()-np.minimum(nm,0).sum())
            h,m = np.maximum(nh,0),np.maximum(nm,0)
            if year%5==0:
                for k,v in [('hombres',h),('mujeres',m),('total',h+m)]: proy[k].append(agrupar(v))
        return proy


# =========================================================
# PLANTILLAS
# =========================================================
PLANTILLAS = {'Aragón': {'2025 · Intercensal': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\tPob_Inicial_Total\tPob_Inicial_Mujeres\tFecha_Inicial\n0\t1\t8717.5\t4181.5\t0\t0\t22\t8\t0.0\t0.0\t8787.0\t4239.0\t2026-01-01\n1-4\t4\t38214.0\t18655.5\t0\t0\t4\t3\t1031.0\t507.0\t38021.0\t18461.0\t2026-01-01\n5-9\t5\t58094.0\t28288.5\t0\t0\t2\t0\t1260.0\t613.0\t57099.0\t27851.0\t2026-01-01\n10-14\t5\t68286.5\t33167.5\t2\t2\t4\t0\t1551.0\t739.0\t68418.0\t33230.0\t2026-01-01\n15-19\t5\t73201.5\t34877.0\t149\t68\t16\t5\t2397.0\t998.0\t74255.0\t35434.0\t2026-01-01\n20-24\t5\t73491.5\t34726.5\t687\t319\t30\t9\t3215.0\t1180.0\t74961.0\t35301.0\t2026-01-01\n25-29\t5\t72805.5\t34126.0\t1404\t683\t27\t4\t3526.0\t1173.0\t74638.0\t34694.0\t2026-01-01\n30-34\t5\t75691.5\t36509.0\t2923\t1414\t29\t11\t3035.0\t1200.0\t76842.0\t36881.0\t2026-01-01\n35-39\t5\t81365.0\t39796.5\t2659\t1278\t53\t21\t2146.0\t892.0\t81528.0\t39705.0\t2026-01-01\n40-44\t5\t93119.5\t45705.0\t793\t392\t79\t27\t1939.0\t808.0\t92164.0\t45161.0\t2026-01-01\n45-49\t5\t111157.0\t54380.5\t87\t37\t162\t58\t1303.0\t594.0\t110721.0\t54201.0\t2026-01-01\n50-54\t5\t109745.5\t53785.0\t4\t2\t224\t74\t887.0\t416.0\t110914.0\t54333.0\t2026-01-01\n55-59\t5\t102467.5\t50970.5\t0\t0\t354\t133\t446.0\t269.0\t103288.0\t51338.0\t2026-01-01\n60-64\t5\t95775.5\t48113.0\t0\t0\t521\t175\t267.0\t164.0\t96430.0\t48347.0\t2026-01-01\n65-69\t5\t83995.5\t43103.0\t0\t0\t740\t256\t220.0\t146.0\t85317.0\t43826.0\t2026-01-01\n70-74\t5\t68155.0\t36162.5\t0\t0\t913\t308\t209.0\t142.0\t69153.0\t36674.0\t2026-01-01\n75-79\t5\t59952.5\t33145.5\t0\t0\t1415\t552\t119.0\t86.0\t59964.0\t33125.0\t2026-01-01\n80-84\t5\t45659.5\t26376.0\t0\t0\t1873\t838\t98.0\t65.0\t46281.0\t26711.0\t2026-01-01\n85-89\t5\t29279.0\t18314.5\t0\t0\t2550\t1339\t50.0\t31.0\t29357.0\t18308.0\t2026-01-01\n90-94\t5\t18762.5\t12664.0\t0\t0\t3057\t1895\t37.37338829824205\t22.981647885262696\t18862.0\t12702.0\t2026-01-01\n95+\t5\t5947.5\t4418.5\t0\t0\t1766\t1247\t11.626611701757954\t8.018352114737304\t6146.0\t4576.0\t2026-01-01\n'}, 'España': {'2025 · Intercensal · Residentes': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\tPob_Inicial_Total\tPob_Inicial_Mujeres\tFecha_Inicial\n0\t1\t320834.5\t155784.0\t0\t0\t835\t374\t5366.695094743645\t2620.632499457377\t322762.0\t156716.0\t2026-01-01\n1-4\t4\t1380506.0\t671217.5\t0\t0\t215\t107\t23092.304905256355\t11291.367500542625\t1367651.0\t664489.0\t2026-01-01\n5-9\t5\t2113323.5\t1028033.0\t0\t0\t140\t62\t34997.0\t17055.0\t2077774.0\t1011039.0\t2026-01-01\n10-14\t5\t2476376.0\t1201275.5\t60\t25\t198\t89\t41300.0\t19583.0\t2469830.0\t1198197.0\t2026-01-01\n15-19\t5\t2719861.0\t1309995.5\t5396\t2636\t478\t154\t68106.0\t28606.0\t2742456.0\t1319081.0\t2026-01-01\n20-24\t5\t2732807.0\t1319466.5\t25495\t12283\t665\t193\t87656.0\t37730.0\t2771983.0\t1336082.0\t2026-01-01\n25-29\t5\t2743463.5\t1333438.0\t55841\t27214\t768\t184\t92072.0\t38404.0\t2788956.0\t1350945.0\t2026-01-01\n30-34\t5\t2891431.5\t1420299.0\t106336\t51609\t1004\t327\t75603.0\t33243.0\t2909177.0\t1425424.0\t2026-01-01\n35-39\t5\t3067732.5\t1528887.5\t95292\t46009\t1676\t604\t60666.0\t27794.0\t3073323.0\t1528426.0\t2026-01-01\n40-44\t5\t3502859.0\t1754645.0\t29656\t14536\t2868\t1023\t43644.0\t21292.0\t3458837.0\t1733390.0\t2026-01-01\n45-49\t5\t4070650.5\t2026479.0\t3297\t1615\t5313\t1902\t28525.0\t15831.0\t4054016.0\t2020484.0\t2026-01-01\n50-54\t5\t3981953.0\t1988387.0\t311\t142\t8846\t3138\t19241.0\t11841.0\t4019925.0\t2006806.0\t2026-01-01\n55-59\t5\t3698872.5\t1874141.0\t0\t0\t13995\t4694\t13048.0\t8345.0\t3723796.0\t1885388.0\t2026-01-01\n60-64\t5\t3364239.5\t1732527.0\t0\t0\t20725\t6928\t10927.0\t6713.0\t3399662.0\t1750416.0\t2026-01-01\n65-69\t5\t2890484.5\t1515513.0\t0\t0\t27529\t9407\t8503.0\t4872.0\t2941882.0\t1541950.0\t2026-01-01\n70-74\t5\t2332602.0\t1252068.0\t0\t0\t34516\t12336\t3337.0\t2254.0\t2364613.0\t1269251.0\t2026-01-01\n75-79\t5\t2008902.0\t1118523.5\t0\t0\t48473\t19208\t574.0\t418.0\t2009860.0\t1118105.0\t2026-01-01\n80-84\t5\t1480566.5\t863338.5\t0\t0\t64193\t29071\t-874.0\t-355.0\t1496980.0\t871809.0\t2026-01-01\n85-89\t5\t914270.5\t577065.0\t0\t0\t79370\t43251\t-1225.0\t-736.0\t932303.0\t586464.0\t2026-01-01\n90-94\t5\t522307.0\t356613.0\t0\t0\t84306\t52919\t-1364.030297240191\t-1015.9999727466168\t528006.0\t359472.0\t2026-01-01\n95+\t5\t159417.0\t120392.0\t0\t0\t46290\t33685\t-424.969702759809\t-343.0000272533831\t164830.0\t124315.0\t2026-01-01\n'}, 'Comarca': {'2024 · Intercensal · Bayesiano V3.1': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\tPob_Inicial_Total\tPob_Inicial_Mujeres\tFecha_Inicial\n0\t1\t210.0\t100.5\t0.0\t0.0\t0.7315868383142194\t0.3215727080766786\t5.337411938934741\t2.731902873169026\t206.0\t101.0\t2025-01-01\n1-4\t4\t993.5\t480.0\t0.0\t0.0\t0.1666261667066622\t0.0899981760607492\t21.349647755738964\t10.927611492676103\t967.0\t458.0\t2025-01-01\n5-9\t5\t1582.5\t783.0\t0.0\t0.0\t0.1511048099890317\t0.0610719244866002\t30.069172419328183\t15.54350318247695\t1576.0\t784.0\t2025-01-01\n10-14\t5\t1902.0\t921.0\t0.0\t0.0\t0.1937969509025349\t0.1115504101653791\t28.17678900035177\t14.045362897190712\t1889.0\t910.0\t2025-01-01\n15-19\t5\t2007.5\t956.5\t5.156938286973675\t2.590351489770187\t0.3858767671703336\t0.1272013277555991\t30.564220886575526\t14.84295701249992\t2037.0\t971.0\t2025-01-01\n20-24\t5\t2107.5\t997.5\t22.5951860400676\t11.349655660679115\t0.619819251626742\t0.1944296425924271\t40.1990457979326\t19.993859200906037\t2138.0\t1020.0\t2025-01-01\n25-29\t5\t1837.0\t841.0\t34.99367787554602\t17.577469531956297\t0.5884118156640711\t0.1407013734769652\t48.76542602307998\t24.80594056790376\t1820.0\t841.0\t2025-01-01\n30-34\t5\t1955.5\t930.0\t70.88926181379162\t35.60797021983082\t0.813820792205089\t0.2862305421881663\t46.30105727611869\t23.054760595749272\t1940.0\t916.0\t2025-01-01\n35-39\t5\t2144.5\t1054.0\t58.32661517436099\t29.297700709702067\t1.1322019588373586\t0.3573797262751686\t39.18989048151758\t20.16055101833915\t2138.0\t1041.0\t2025-01-01\n40-44\t5\t2615.0\t1280.5\t17.38584017106125\t8.732979625095282\t2.2638551972309817\t0.6446080215899552\t27.91097730393609\t15.00043179076679\t2563.0\t1265.0\t2025-01-01\n45-49\t5\t3189.0\t1528.0\t2.42786059684144\t1.2195244472613689\t4.625208855056464\t1.633545173340022\t18.222375027856383\t10.5400518407708\t3190.0\t1540.0\t2025-01-01\n50-54\t5\t2949.0\t1419.0\t0.0\t0.0\t7.196498741863051\t2.436062548328292\t13.628479199163138\t8.235674848124008\t2998.0\t1439.0\t2025-01-01\n55-59\t5\t3010.5\t1499.0\t0.0\t0.0\t12.684862208382736\t4.163698653318408\t10.132096507768464\t6.108980342191629\t2991.0\t1486.0\t2025-01-01\n60-64\t5\t2883.0\t1421.5\t0.0\t0.0\t19.13826319517776\t6.134405768918047\t8.0197164592152\t4.879857160899099\t2905.0\t1443.0\t2025-01-01\n65-69\t5\t2408.0\t1170.0\t0.0\t0.0\t24.52789003504421\t7.675052846276729\t33.874034859512534\t16.35316424635839\t2484.0\t1204.0\t2025-01-01\n70-74\t5\t2092.5\t1069.0\t0.0\t0.0\t32.72768566899379\t11.11149899964349\t16.76545261247108\t9.256508063976446\t2096.0\t1073.0\t2025-01-01\n75-79\t5\t1784.5\t956.5\t0.0\t0.0\t46.22926742986565\t17.572834743442904\t8.328456241929846\t4.928684556871668\t1805.0\t960.0\t2025-01-01\n80-84\t5\t1429.5\t793.5\t0.0\t0.0\t65.92182707484456\t29.292406095251327\t2.4178458965243936\t1.761984429721832\t1487.0\t830.0\t2025-01-01\n85-89\t5\t887.0\t519.5\t0.0\t0.0\t82.77613043766684\t42.21862888857891\t1.4887676965233003\t1.5021526244172303\t839.0\t494.0\t2025-01-01\n90-94\t5\t515.5\t329.5\t0.0\t0.0\t94.1176978107348\t55.30604908642432\t-0.3367560838538456\t-0.3063357931858233\t516.0\t334.0\t2025-01-01\n95+\t5\t133.5\t93.0\t0.0\t0.0\t39.53474753276743\t26.53714429856301\t-0.4041073006246148\t-0.367602951822988\t132.0\t89.0\t2025-01-01\n', '2024 · Intercensal · Observada': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\tPob_Inicial_Total\tPob_Inicial_Mujeres\tFecha_Inicial\n0\t1\t210.0\t100.5\t0\t0\t2\t1\t5.337411938934741\t2.731902873169026\t206.0\t101.0\t2025-01-01\n1-4\t4\t993.5\t480.0\t0\t0\t1\t0\t21.349647755738964\t10.927611492676103\t967.0\t458.0\t2025-01-01\n5-9\t5\t1582.5\t783.0\t0\t0\t0\t0\t30.069172419328183\t15.54350318247695\t1576.0\t784.0\t2025-01-01\n10-14\t5\t1902.0\t921.0\t0\t0\t0\t0\t28.17678900035177\t14.045362897190712\t1889.0\t910.0\t2025-01-01\n15-19\t5\t2007.5\t956.5\t3\t1\t0\t0\t30.564220886575526\t14.84295701249992\t2037.0\t971.0\t2025-01-01\n20-24\t5\t2107.5\t997.5\t28\t17\t1\t0\t40.1990457979326\t19.993859200906037\t2138.0\t1020.0\t2025-01-01\n25-29\t5\t1837.0\t841.0\t34\t15\t1\t0\t48.76542602307998\t24.80594056790376\t1820.0\t841.0\t2025-01-01\n30-34\t5\t1955.5\t930.0\t65\t39\t1\t1\t46.30105727611869\t23.054760595749272\t1940.0\t916.0\t2025-01-01\n35-39\t5\t2144.5\t1054.0\t59\t23\t0\t0\t39.18989048151758\t20.16055101833915\t2138.0\t1041.0\t2025-01-01\n40-44\t5\t2615.0\t1280.5\t12\t6\t2\t0\t27.91097730393609\t15.00043179076679\t2563.0\t1265.0\t2025-01-01\n45-49\t5\t3189.0\t1528.0\t0\t0\t4\t0\t18.222375027856383\t10.5400518407708\t3190.0\t1540.0\t2025-01-01\n50-54\t5\t2949.0\t1419.0\t0\t0\t5\t2\t13.628479199163138\t8.235674848124008\t2998.0\t1439.0\t2025-01-01\n55-59\t5\t3010.5\t1499.0\t0\t0\t20\t2\t10.132096507768464\t6.108980342191629\t2991.0\t1486.0\t2025-01-01\n60-64\t5\t2883.0\t1421.5\t0\t0\t15\t6\t8.0197164592152\t4.879857160899099\t2905.0\t1443.0\t2025-01-01\n65-69\t5\t2408.0\t1170.0\t0\t0\t31\t9\t33.874034859512534\t16.35316424635839\t2484.0\t1204.0\t2025-01-01\n70-74\t5\t2092.5\t1069.0\t0\t0\t27\t7\t16.76545261247108\t9.256508063976446\t2096.0\t1073.0\t2025-01-01\n75-79\t5\t1784.5\t956.5\t0\t0\t55\t28\t8.328456241929846\t4.928684556871668\t1805.0\t960.0\t2025-01-01\n80-84\t5\t1429.5\t793.5\t0\t0\t61\t22\t2.4178458965243936\t1.761984429721832\t1487.0\t830.0\t2025-01-01\n85-89\t5\t887.0\t519.5\t0\t0\t94\t51\t1.4887676965233003\t1.5021526244172303\t839.0\t494.0\t2025-01-01\n90-94\t5\t515.5\t329.5\t0\t0\t101\t55\t-0.3367560838538456\t-0.3063357931858233\t516.0\t334.0\t2025-01-01\n95+\t5\t133.5\t93.0\t0\t0\t41\t31\t-0.4041073006246148\t-0.367602951822988\t132.0\t89.0\t2025-01-01\n'}, 'Utiel': {'2024 · Intercensal · Bayesiano V3.1': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\tPob_Inicial_Total\tPob_Inicial_Mujeres\tFecha_Inicial\n0\t1\t66.5\t30.0\t0.0\t0.0\t0.232728342230234\t0.0953618931951787\t1.2164565497116686\t0.6219957434447334\t58.0\t30.0\t2025-01-01\n1-4\t4\t291.5\t142.0\t0.0\t0.0\t0.0489146538790886\t0.026471494781058\t4.865826198846674\t2.4879829737789336\t287.0\t137.0\t2025-01-01\n5-9\t5\t507.0\t244.5\t0.0\t0.0\t0.0486914361239484\t0.0189673415163593\t6.853031600222621\t3.538922599581805\t512.0\t246.0\t2025-01-01\n10-14\t5\t556.0\t261.0\t0.0\t0.0\t0.0562428136467176\t0.0313792207830999\t6.421988484135864\t3.197828159628242\t555.0\t256.0\t2025-01-01\n15-19\t5\t565.5\t268.0\t1.401094278281933\t0.7136659994245051\t0.1092475178914516\t0.0355130690633862\t6.966313549748443\t3.3794232483816784\t568.0\t269.0\t2025-01-01\n20-24\t5\t604.0\t290.0\t6.490831991789353\t3.3061915763421426\t0.176703779434746\t0.0560546410060056\t9.162094514090988\t4.5521733002062845\t609.0\t299.0\t2025-01-01\n25-29\t5\t529.0\t245.5\t10.2919696911591\t5.242351602987407\t0.1686826972005644\t0.0407359473254512\t11.114265657040832\t5.647781111442376\t517.0\t243.0\t2025-01-01\n30-34\t5\t543.0\t271.0\t20.91150508934442\t10.651553154123\t0.22352643646652\t0.0829458673776203\t10.552841675404627\t5.249074957067916\t530.0\t258.0\t2025-01-01\n35-39\t5\t637.0\t314.0\t18.06035324877744\t9.199281055557048\t0.3362424186843518\t0.1057669252256979\t8.931770866570163\t4.590125455068289\t630.0\t314.0\t2025-01-01\n40-44\t5\t826.0\t411.0\t5.871225293679078\t2.990586666443276\t0.7125586418427021\t0.2058252883524183\t6.360886779569224\t3.41527688093351\t819.0\t403.0\t2025-01-01\n45-49\t5\t1007.5\t484.5\t0.8488773049174558\t0.4323869418306142\t1.4613089504918135\t0.5156606098470066\t4.152507003137464\t2.3997439458897816\t1019.0\t499.0\t2025-01-01\n50-54\t5\t865.0\t418.5\t0.0\t0.0\t2.11324740728281\t0.7148404308588515\t3.105483793388757\t1.8750866841710911\t875.0\t423.0\t2025-01-01\n55-59\t5\t899.0\t462.0\t0.0\t0.0\t3.758135874368952\t1.2762169263493883\t2.308779353030907\t1.3908839171954157\t882.0\t454.0\t2025-01-01\n60-64\t5\t885.0\t442.0\t0.0\t0.0\t5.845866184307889\t1.8914057226634216\t1.8274145723187816\t1.1110389071689917\t904.0\t454.0\t2025-01-01\n65-69\t5\t720.5\t356.5\t0.0\t0.0\t7.311636777627635\t2.325528137932612\t7.720745262385749\t3.723265073947667\t734.0\t357.0\t2025-01-01\n70-74\t5\t627.0\t330.0\t0.0\t0.0\t9.792737493432128\t3.4369643499354736\t3.820714327468101\t2.1075085324232083\t624.0\t328.0\t2025-01-01\n75-79\t5\t570.5\t310.5\t0.0\t0.0\t14.779326494355118\t5.70080617483474\t1.8978319229972744\t1.122155858930603\t568.0\t306.0\t2025-01-01\n80-84\t5\t459.0\t255.0\t0.0\t0.0\t21.33927362196039\t9.433181015071764\t0.5508043936623382\t0.4011660978384528\t481.0\t270.0\t2025-01-01\n85-89\t5\t275.5\t168.0\t0.0\t0.0\t25.546725175718365\t13.60770534859161\t0.3389541208230783\t0.3420079635949943\t258.0\t157.0\t2025-01-01\n90-94\t5\t174.5\t115.5\t0.0\t0.0\t30.71648403928049\t18.70271412166657\t-0.0766866475243411\t-0.0697460957699865\t173.0\t115.0\t2025-01-01\n95+\t5\t41.0\t31.5\t0.0\t0.0\t12.099757021960436\t9.01389448715633\t-0.0920239770292094\t-0.0836953149239838\t36.0\t29.0\t2025-01-01\n', '2024 · Intercensal · Observada': 'EDADES\tAmplitud\tPob_Total\tPob_Mujeres\tNacimientos_Total\tNacimientos_Mujeres\tDefunciones_Total\tDefunciones_Mujeres\tMigraciones_Total\tMigraciones_Mujeres\tPob_Inicial_Total\tPob_Inicial_Mujeres\tFecha_Inicial\n0\t1\t66.5\t30.0\t0\t0\t1\t1\t1.2164565497116686\t0.6219957434447334\t58.0\t30.0\t2025-01-01\n1-4\t4\t291.5\t142.0\t0\t0\t1\t0\t4.865826198846674\t2.4879829737789336\t287.0\t137.0\t2025-01-01\n5-9\t5\t507.0\t244.5\t0\t0\t0\t0\t6.853031600222621\t3.538922599581805\t512.0\t246.0\t2025-01-01\n10-14\t5\t556.0\t261.0\t0\t0\t0\t0\t6.421988484135864\t3.197828159628242\t555.0\t256.0\t2025-01-01\n15-19\t5\t565.5\t268.0\t1\t0\t0\t0\t6.966313549748443\t3.3794232483816784\t568.0\t269.0\t2025-01-01\n20-24\t5\t604.0\t290.0\t9\t7\t0\t0\t9.162094514090988\t4.5521733002062845\t609.0\t299.0\t2025-01-01\n25-29\t5\t529.0\t245.5\t4\t2\t0\t0\t11.114265657040832\t5.647781111442376\t517.0\t243.0\t2025-01-01\n30-34\t5\t543.0\t271.0\t15\t12\t1\t1\t10.552841675404627\t5.249074957067916\t530.0\t258.0\t2025-01-01\n35-39\t5\t637.0\t314.0\t23\t9\t0\t0\t8.931770866570163\t4.590125455068289\t630.0\t314.0\t2025-01-01\n40-44\t5\t826.0\t411.0\t6\t3\t1\t0\t6.360886779569224\t3.41527688093351\t819.0\t403.0\t2025-01-01\n45-49\t5\t1007.5\t484.5\t0\t0\t0\t0\t4.152507003137464\t2.3997439458897816\t1019.0\t499.0\t2025-01-01\n50-54\t5\t865.0\t418.5\t0\t0\t1\t1\t3.105483793388757\t1.8750866841710911\t875.0\t423.0\t2025-01-01\n55-59\t5\t899.0\t462.0\t0\t0\t9\t0\t2.308779353030907\t1.3908839171954157\t882.0\t454.0\t2025-01-01\n60-64\t5\t885.0\t442.0\t0\t0\t4\t1\t1.8274145723187816\t1.1110389071689917\t904.0\t454.0\t2025-01-01\n65-69\t5\t720.5\t356.5\t0\t0\t13\t5\t7.720745262385749\t3.723265073947667\t734.0\t357.0\t2025-01-01\n70-74\t5\t627.0\t330.0\t0\t0\t8\t3\t3.820714327468101\t2.1075085324232083\t624.0\t328.0\t2025-01-01\n75-79\t5\t570.5\t310.5\t0\t0\t21\t9\t1.8978319229972744\t1.122155858930603\t568.0\t306.0\t2025-01-01\n80-84\t5\t459.0\t255.0\t0\t0\t21\t8\t0.5508043936623382\t0.4011660978384528\t481.0\t270.0\t2025-01-01\n85-89\t5\t275.5\t168.0\t0\t0\t27\t14\t0.3389541208230783\t0.3420079635949943\t258.0\t157.0\t2025-01-01\n90-94\t5\t174.5\t115.5\t0\t0\t39\t23\t-0.0766866475243411\t-0.0697460957699865\t173.0\t115.0\t2025-01-01\n95+\t5\t41.0\t31.5\t0\t0\t14\t11\t-0.0920239770292094\t-0.0836953149239838\t36.0\t29.0\t2025-01-01\n'}}

PLANTILLA_INICIAL = PLANTILLAS["Aragón"]["2025 · Intercensal"]

COLUMNAS_REQUERIDAS = [
    'EDADES', 'Amplitud', 'Pob_Total', 'Pob_Mujeres',
    'Nacimientos_Total', 'Nacimientos_Mujeres',
    'Defunciones_Total', 'Defunciones_Mujeres',
    'Migraciones_Total', 'Migraciones_Mujeres'
]


def movimiento(modelo):
    df = modelo.df
    out = {}
    for nombre, sexo in [('Total','total'), ('Hombres','hombres'), ('Mujeres','mujeres')]:
        def serie(k):
            return df[k+'_Total'] if sexo=='total' else df[k+'_Mujeres'] if sexo=='mujeres' else df[k+'_Total']-df[k+'_Mujeres']
        P, B, D, M = [serie(k).sum() for k in ['Pob','Nacimientos','Defunciones','Migraciones']]
        def tasa(x,y): return 1000*x/y if y>0 else np.nan
        tv = modelo._tabla_vida_clasica(sexo)
        e65 = tv.loc[tv.EDADES=='65-69','e_x']
        out[nombre] = {'Población media anual':P, 'Nacimientos':B, 'Defunciones':D, 'Saldo vegetativo':B-D, 'Saldo migratorio':M, 'Saldo demográfico (natural + migratorio)':B-D+M, 'Tasa bruta de natalidad (‰)':tasa(B,P) if sexo=='total' else np.nan, 'Tasa bruta de mortalidad (‰)':tasa(D,P), 'Mortalidad infantil (‰)':tasa(serie('Defunciones').iloc[0],B), 'Tasa de crecimiento natural (‰)':tasa(B-D,P), 'Tasa de saldo migratorio (‰)':tasa(M,P), 'Tasa de crecimiento demográfico (‰)':tasa(B-D+M,P), 'Esperanza de vida al nacimiento (años)':tv.e_x.iloc[0], 'Esperanza de vida a los 65 años (años)':e65.iloc[0] if len(e65) else np.nan}
    return pd.DataFrame(out)

def estructura(df, total=None, mujeres=None):
    a = np.array([int(re.match(r'\d+', str(e)).group()) for e in df.EDADES])
    w = df.Amplitud.to_numpy()
    t = np.asarray(df.get('Pob_Inicial_Total', df.Pob_Total) if total is None else total, dtype=float)
    m = np.asarray(df.get('Pob_Inicial_Mujeres', df.Pob_Mujeres) if mujeres is None else mujeres, dtype=float)
    def calc(x):
        def n(lo,hi=999):
            return x[(a>=lo)&(a<hi)].sum() if hi<=a[-1] or hi==999 else np.nan
        def r(u,v): return 100*u/v if v>0 else np.nan
        N=x.sum(); j=n(0,15); act=n(15,65); old=n(65)
        mid=a+w/2; mid[-1]=a[-1]+2.5
        med=np.nan
        if N>0 and (x>=0).all():
            k=min(np.searchsorted(np.cumsum(x),N/2),len(x)-1)
            if k<len(x)-1 and x[k]>0: med=a[k]+w[k]*(N/2-x[:k].sum())/x[k]
        return {'Población':N,'Edad media (aprox.)':np.dot(x,mid)/N if N>0 else np.nan,'Edad mediana (aprox.)':med,'Menores de 15 (%)':r(j,N),'Grado de juventud (0-24, %)':r(n(0,25),N),'Grado de envejecimiento (65+, %)':r(old,N),'Envejecimiento avanzado (80+, %)':r(n(80),N) if a[-1]>=80 else np.nan,'Índice de envejecimiento':r(old,j),'Sobreenvejecimiento (80+/65+)':r(n(80),old) if a[-1]>=80 else np.nan,'Dependencia juvenil':r(j,act),'Dependencia de mayores':r(old,act),'Dependencia total':r(j+old,act),'Reemplazo en edad activa (20-29/55-64)':r(n(20,30),n(55,65)),'Envejecimiento en edad activa (45-64/15-44)':r(n(45,65),n(15,45)),'Población en edad activa (%)':r(act,N)}
    out=pd.DataFrame({'Total':calc(t),'Hombres':calc(t-m),'Mujeres':calc(m)})
    def ratio(u,v): return 100*u/v if v>0 else np.nan
    out.loc['Masculinidad (H/M)','Total']=ratio((t-m).sum(),m.sum())
    out.loc['Feminización 65+ (M/H)','Total']=ratio(m[a>=65].sum(),(t-m)[a>=65].sum())
    out.loc['Feminización 85+ (M/H)','Total']=ratio(m[a>=85].sum(),(t-m)[a>=85].sum()) if a[-1]>=85 else np.nan
    out.loc['Mujeres de 15-49 años','Mujeres']=m[(a>=15)&(a<50)].sum() if a[-1]>=50 else np.nan
    out.loc['Mujeres de 15-49 (%)','Mujeres']=ratio(out.loc['Mujeres de 15-49 años','Mujeres'],m.sum())
    out.loc['Concentración fecundidad (25-39/15-49)','Mujeres']=ratio(m[(a>=25)&(a<40)].sum(),out.loc['Mujeres de 15-49 años','Mujeres'])
    out.loc['Relación niños-mujeres (0-4/15-49)','Total']=ratio(t[a<5].sum(),out.loc['Mujeres de 15-49 años','Mujeres'])
    return out

def leer_texto_tabulado(texto):
    df = pd.read_csv(StringIO(texto.strip()), sep='\t')
    return normalizar_dataframe(df)


def normalizar_dataframe(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    faltan = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltan:
        raise ValueError('Faltan columnas obligatorias: ' + ', '.join(faltan))

    opc = ['Pob_Inicial_Total', 'Pob_Inicial_Mujeres', 'Fecha_Inicial']
    presentes = [c for c in opc if c in df.columns]
    if presentes and len(presentes) != 3:
        raise ValueError('La población inicial requiere las tres columnas opcionales.')
    df = df[COLUMNAS_REQUERIDAS + presentes].copy()
    if presentes:
        for c in opc[:2]:
            df[c] = pd.to_numeric(df[c], errors='raise')
        if not np.isfinite(df[opc[:2]]).all().all() or (df[opc[:2]] < 0).any().any() or (df[opc[1]] > df[opc[0]]).any():
            raise ValueError('Población inicial no válida.')
        if df['Fecha_Inicial'].nunique() != 1 or pd.to_datetime(df['Fecha_Inicial'], errors='coerce').isna().any():
            raise ValueError('Fecha inicial única y válida requerida.')
    df['EDADES'] = df['EDADES'].astype(str).str.strip()

    numericas = [c for c in COLUMNAS_REQUERIDAS if c != 'EDADES']
    for col in numericas:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col]).all():
            raise ValueError(f'Valores ausentes o no finitos: {col}.')
    for k in ['Pob','Nacimientos','Defunciones']:
        if (df[k+'_Mujeres']<0).any() or (df[k+'_Total']<df[k+'_Mujeres']).any():
            raise ValueError(f'Efectivos incompatibles: {k}.')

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

p_editor, p_estructura, p_indicadores, p_tablas, p_simulacion, p_metodologia = st.tabs([
    '📝 Editor de datos',
    '👥 Estructura',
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

with p_estructura:
    st.subheader('Estructura demográfica')
    if st.session_state.datos_df is None:
        st.info('Aplica primero una base de datos.')
    else:
        df = st.session_state.datos_df
        st.caption('Población a '+str(df.Fecha_Inicial.iloc[0]) if 'Fecha_Inicial' in df else 'Población de referencia aportada (sin fecha inicial diferenciada).')
        est = estructura(df)
        cols = st.columns(3)
        for col, nombre in zip(cols, ['Edad media (aprox.)','Grado de juventud (0-24, %)','Grado de envejecimiento (65+, %)']):
            col.metric(nombre, f'{est.loc[nombre,"Total"]:.1f}')
        st.dataframe(est.style.format('{:,.1f}', na_rep='—'), use_container_width=True)
        st.download_button('Descargar indicadores de estructura', descargar_csv(est.reset_index(names='Indicador')), 'estructura.tsv')
        t=df.get('Pob_Inicial_Total',df.Pob_Total); m=df.get('Pob_Inicial_Mujeres',df.Pob_Mujeres)
        st.bar_chart(pd.DataFrame({'Hombres':t-m,'Mujeres':m,'Edad':df.EDADES}).set_index('Edad'))
        grupos = pd.DataFrame({'Total':t,'Hombres':t-m,'Mujeres':m})
        edades = df.EDADES.str.extract(r'^(\d+)')[0].astype(int)
        grupos['Grupo'] = pd.cut(edades, [-1,14,24,44,64,79,999], labels=['0-14','15-24','25-44','45-64','65-79','80+'])
        if int(edades.iloc[-1]) >= 80:
            grandes = grupos.groupby('Grupo', observed=False).sum()
            st.markdown('### Grandes grupos de edad')
            st.dataframe(grandes.style.format('{:,.0f}'), use_container_width=True)
            st.dataframe((100*grandes/grandes.sum()).style.format('{:.1f}%', na_rep='—'), use_container_width=True)
        st.caption('Edades agrupadas: edad media aproximada (grupo abierto: edad inferior + 2,5); mediana interpolada. Dependencia y reemplazo se refieren a edades potencialmente activas.')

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

        st.markdown('### Movimiento natural, migratorio y esperanza de vida')
        tasas = movimiento(modelo)
        st.caption('Tasas por mil; esperanza de vida en años. Los nacimientos se clasifican por sexo del recién nacido. — indica no aplicable o no calculable.')
        st.dataframe(tasas.style.format('{:,.2f}', na_rep='—'), use_container_width=True)
        st.download_button('Descargar indicadores de movimiento y esperanza de vida', descargar_csv(tasas.reset_index(names='Indicador')), 'movimiento.tsv')

        st.markdown('### Indicadores reproductivos')
        edades = df.EDADES.str.extract(r'^(\d+)')[0].astype(int)
        fx = df.Nacimientos_Total.div(df.Pob_Mujeres.replace(0,np.nan))*df.Amplitud
        mask = (edades>=15)&(edades<50)
        isf = fx[mask].sum(min_count=7) if edades.iloc[-1]>=50 else np.nan
        emm = (fx[mask]*(edades[mask]+df.Amplitud[mask]/2)).sum()/isf if isf>0 else np.nan
        rep = pd.DataFrame({
            'Indicador': ['ISF (15-49)', 'Edad media a la maternidad (15-49)', 'Ro', 'Tc', 'r', 'λ'],
            'Valor': [f'{isf:.3f}', f'{emm:.2f}', f'{Ro:.4f}', f'{Tc:.2f}', f'{r:.6f}', f'{lam:.6f}']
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
    st.caption('Se utiliza la población inicial de enero si está disponible; las tasas se calculan con la población media anual. Las proyecciones son aproximadas.')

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
            if modelo.ajuste_migratorio > 0:
                st.warning(f'Se han limitado salidas migratorias que excedían los efectivos disponibles: {modelo.ajuste_migratorio:,.1f} personas acumuladas.')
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
            st.subheader('Evolución de la estructura')
            sexo_est = st.selectbox('Estructura proyectada por sexo', ['Total','Hombres','Mujeres'])
            evol = pd.DataFrame({f'Año +{i*5}':estructura(st.session_state.datos_df, total, proy['mujeres'][i])[sexo_est] for i,total in enumerate(proy['total'])})
            st.dataframe(evol.style.format('{:,.1f}', na_rep='—'), use_container_width=True)
            st.download_button('Descargar evolución de estructura', descargar_csv(evol.reset_index(names='Indicador')), 'estructura_proyectada.tsv')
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
    st.markdown('### Estructura y población inicial\n\nLa estructura y la población inicial de las simulaciones corresponden al 1 de enero de 2026 (España y Aragón) o de 2025 (comarca y Utiel). Las tasas vitales mantienen la población media anual. El grado de juventud es el porcentaje menor de 25 años y el de envejecimiento el porcentaje de 65 y más. El índice de sobreenvejecimiento expresa el porcentaje de personas de 80 y más años entre las de 65 y más, para cada sexo y para el total. Se emplea el umbral de 15 años para garantizar comparabilidad entre edades agrupadas. La edad media aproxima el grupo abierto por su límite inferior más 2,5 años; la mediana se interpola dentro del intervalo cerrado. Los indicadores de dependencia y reemplazo describen edades potencialmente activas, no actividad efectiva.')
    st.markdown("### Datos de partida\n\nDemos Pro permite analizar la estructura demográfica de una población, calcular sus indicadores vitales, construir tablas de vida y simular su evolución futura bajo diferentes supuestos.\n\nLa aplicación incorpora datos de Aragón y España correspondientes a 2025 y de La Plana de Utiel-Requena y Utiel correspondientes a 2024. Las fuentes estadísticas son el Instituto Nacional de Estadística (INE) y el Institut Valencià d'Estadística (IVE).\n\nPara el cálculo de los indicadores anuales se utiliza la media de las poblaciones a 1 de enero de dos años consecutivos, como aproximación a la población expuesta durante el año. Los datos se organizan por sexo y grupos de edad, distinguiendo los menores de un año, el grupo de 1 a 4 años y los sucesivos intervalos quinquenales, con un grupo final abierto de 95 años y más en las tablas incorporadas.\n\nCuando no se dispone de información migratoria con el suficiente detalle por edad, se estima su distribución a partir de los perfiles disponibles, respetando los saldos anuales registrados por sexo.\n\n### Datos observados y estimados\n\nEn poblaciones pequeñas, un reducido número de nacimientos o defunciones puede provocar importantes oscilaciones de los indicadores demográficos de un año a otro, sin que necesariamente se hayan producido cambios sustanciales en las condiciones de mortalidad o fecundidad.\n\nPor este motivo, para La Plana de Utiel-Requena y Utiel se ofrecen dos bases alternativas: una con los acontecimientos observados y otra con estimaciones de mortalidad y fecundidad obtenidas mediante un modelo estadístico bayesiano.\n\nEste procedimiento combina la información demográfica de cada territorio durante el periodo 2021-2024 con los patrones de mortalidad y fecundidad del conjunto de la Comunitat Valenciana. Su finalidad es reducir la variabilidad aleatoria y obtener estimaciones más estables, teniendo en cuenta las particularidades de cada territorio.\n\nLos datos observados describen lo ocurrido durante el año, mientras que los estimados permiten aproximarnos al régimen demográfico subyacente. Ambas bases mantienen la misma población de referencia y el mismo saldo migratorio.\n\n### Indicadores demográficos\n\nLos indicadores de estructura, mortalidad y saldos se desagregan por sexo cuando procede. Los porcentajes de estructura utilizan como denominador la población del sexo correspondiente. Los nacimientos se clasifican por sexo del recién nacido; la tasa bruta de natalidad solo se calcula para el total. La mortalidad infantil por sexo utiliza los nacimientos del mismo sexo. Las tasas de mortalidad y de crecimiento natural, migratorio y demográfico utilizan la población media anual correspondiente. El saldo demográfico suma el saldo vegetativo y el migratorio y puede diferir del cambio censal; en las bases bayesianas incorpora acontecimientos estimados. La esperanza de vida a los 65 años expresa los años restantes bajo las condiciones de mortalidad del periodo. Si no existe población inicial diferenciada, la estructura utiliza la población aportada. Los valores no calculables se muestran sin dato.\n\nLas tasas brutas de natalidad y mortalidad expresan el número de nacimientos y defunciones por cada mil habitantes. Su diferencia constituye la tasa de crecimiento natural. La tasa de mortalidad infantil expresa las defunciones de menores de un año por cada mil nacimientos del periodo.\n\nLa esperanza de vida se obtiene mediante tablas de mortalidad que aplican las tasas específicas por edad a una generación hipotética de 100.000 personas. Expresa los años que viviría, por término medio, una persona si durante toda su vida estuviera sometida a las condiciones de mortalidad del periodo analizado. No constituye una predicción de la duración efectiva de su vida.\n\nLa aplicación proporciona también los siguientes indicadores reproductivos:\n\n- **Tasa neta de reproducción (Ro):** número medio de hijas por mujer, teniendo en cuenta la fecundidad y la supervivencia femenina. Un valor inferior a uno indica que no se alcanza el reemplazo generacional.\n- **Tiempo medio de generación (Tc):** aproxima la edad media a la que se produce la reproducción femenina, teniendo en cuenta la supervivencia.\n- **Tasa intrínseca de crecimiento (r):** aproxima el ritmo anual de crecimiento o disminución natural de la población a largo plazo.\n- **Factor anual de crecimiento (λ):** expresa en forma de multiplicador la tasa intrínseca de crecimiento. Un valor inferior a uno indica disminución y uno superior a uno, crecimiento.\n\nEstos indicadores reproductivos se interpretan bajo el supuesto de que se mantienen las condiciones de mortalidad y fecundidad y en ausencia de migraciones.\n\n### Simulación y escenarios migratorios\n\nLas simulaciones avanzan anualmente por edades simples aproximadas (reparto uniforme dentro de cada grupo cerrado), con resultados cada cinco años. Se aplican probabilidades anuales derivadas de las tablas de vida, fecundidad por edad materna y sexo del recién nacido, y saldos migratorios anuales al final de cada paso. El grupo abierto retiene supervivientes con riesgo constante. Los nacimientos del año se ajustan por supervivencia de medio año. Si las salidas exceden la población disponible se limitan y se muestra un aviso. Los indicadores ISF y edad media a la maternidad utilizan tasas de fecundidad de 15 a 49 años. La edad media poblacional utiliza puntos medios de intervalos de edad exacta.\n\n| Escenario | Saldo migratorio respecto al de referencia |\n| --- | ---: |\n| Base | 100 % |\n| Conservador | 50 % |\n| Nulo | 0 % |\n| Alto | 150 % |\n\nLos escenarios multiplican el perfil migratorio por edad y sexo de la base seleccionada por el factor correspondiente. No cambian el signo de los saldos, salvo en el escenario nulo. Por tanto, si el saldo de partida es negativo, el escenario alto intensifica las pérdidas de población.\n\n### Interpretación de los resultados\n\nLas simulaciones constituyen ejercicios aproximados de evolución demográfica bajo determinados supuestos, no predicciones sobre la población futura. Su finalidad es explorar las consecuencias que tendría la continuidad de las condiciones de mortalidad, fecundidad y migración consideradas.\n\nLa aplicación permite incorporar datos de otros territorios y periodos mediante archivos Excel, CSV o texto tabulado. Para simular la evolución de una población desde una fecha concreta, es preferible utilizar como punto de partida la población observada en esa fecha.\n\nLas estimaciones obtenidas mediante Demos Pro pueden presentar pequeñas diferencias respecto a los indicadores publicados por los organismos estadísticos oficiales, derivadas de los procedimientos de cálculo, la agrupación de edades, la determinación de las poblaciones de referencia y, en su caso, los métodos de estimación estadística empleados. Los contrastes realizados con los indicadores oficiales del INE y del IVE muestran un elevado grado de concordancia. No obstante, los resultados de la aplicación tienen una finalidad analítica y no pretenden sustituir a las estadísticas oficiales.\n")
