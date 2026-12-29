"""Метод ломаных Пиявского–Шуберта."""
import argparse
import ast
import csv
import heapq
import math
from time import perf_counter

FUN = {k:getattr(math,k) for k in ('sin','cos','exp','log','sqrt')}
FUN['abs'] = abs
CON = {'pi':math.pi,'e':math.e}

def compile_expr(s):
    s=s.strip()
    if s.startswith('f(x)') and '=' in s:
        lhs,s=s.split('=',1)
        if lhs.strip()!='f(x)': raise ValueError('Ожидается f(x) = выражение')
    if len(s)>400: raise ValueError('Слишком длинное выражение')
    tree=ast.parse(s.strip().replace('^','**'),mode='eval').body

    def parse(t):
        if isinstance(t,ast.Constant) and type(t.value) in (int,float):
            c=float(t.value)
            return lambda x:c,lambda a,b:(c,c,0)
        if isinstance(t,ast.Name):
            if t.id=='x': return lambda x:x,lambda a,b:(a,b,1)
            if t.id in CON:
                c=CON[t.id]
                return lambda x:c,lambda a,b:(c,c,0)
        if isinstance(t,ast.UnaryOp) and isinstance(t.op,(ast.UAdd,ast.USub)):
            f,B=parse(t.operand)
            if isinstance(t.op,ast.UAdd): return f,B
            def bd(a,b):
                u,v,h=B(a,b)
                return -v,-u,h
            return lambda x:-f(x),bd
        if isinstance(t,ast.BinOp):
            f,F=parse(t.left)
            g,G=parse(t.right)
            op=type(t.op)
            if op is ast.Pow:
                n=t.right.value if isinstance(t.right,ast.Constant) else None
                if type(n) is not int or not 0<=n<=24:
                    raise ValueError('Степень должна быть целым числом от 0 до 24')
                def bd(a,b):
                    l,r,h=F(a,b)
                    q=[l**n,r**n]
                    if n and l<=0<=r: q.append(0)
                    return min(q),max(q),n*max(abs(l),abs(r))**(n-1)*h if n else 0
                return lambda x:f(x)**n,bd
            funcs={ast.Add:float.__add__,ast.Sub:float.__sub__,
                   ast.Mult:float.__mul__,ast.Div:float.__truediv__}
            if op in funcs:
                def bd(a,b):
                    l,r,h=F(a,b)
                    u,v,k=G(a,b)
                    if op is ast.Add: return l+u,r+v,h+k
                    if op is ast.Sub: return l-v,r-u,h+k
                    if op is ast.Div:
                        if u<=0<=v: raise ValueError('Автооценка знаменателя содержит 0')
                        u,v,k=1/v,1/u,k/min(abs(u),abs(v))**2
                    q=[l*u,l*v,r*u,r*v]
                    return min(q),max(q),h*max(abs(u),abs(v))+k*max(abs(l),abs(r))
                return lambda x:funcs[op](float(f(x)),float(g(x))),bd
        if (isinstance(t,ast.Call) and isinstance(t.func,ast.Name)
                and t.func.id in FUN and len(t.args)==1 and not t.keywords):
            name=t.func.id
            f,F=parse(t.args[0])
            fn=FUN[name]
            def bd(a,b):
                l,r,h=F(a,b)
                if name in ('sin','cos'): return -1,1,h
                if name=='abs':
                    return 0 if l<=0<=r else min(abs(l),abs(r)),max(abs(l),abs(r)),h
                if name=='exp': return fn(l),fn(r),fn(r)*h
                if l<=0: raise ValueError('Для автооценки log и sqrt нужен положительный аргумент')
                return fn(l),fn(r),h/l if name=='log' else h/(2*math.sqrt(l))
            return lambda x:fn(f(x)),bd
        raise ValueError('Неподдерживаемое имя или операция')
    f,bd=parse(tree)
    def evaluate(x):
        y=float(f(x))
        if not math.isfinite(y): raise ValueError('Значение функции не конечно')
        return y
    return evaluate,lambda a,b:max(1e-12,bd(a,b)[2]*(1+1e-12))



def second_derivative_bound(expr,a,b,parts=4096):
    import sympy as sp

    compile_expr(expr)
    x=sp.Symbol('x',real=True)
    s=expr.strip()
    if s.startswith('f(x)'): s=s.split('=',1)[1]
    tree=ast.parse(s.strip().replace('^','**'),mode='eval').body

    def convert(t):
        if isinstance(t,ast.Constant): return sp.sympify(t.value)
        if isinstance(t,ast.Name): return {'x':x,'pi':sp.pi,'e':sp.E}[t.id]
        if isinstance(t,ast.UnaryOp):
            z=convert(t.operand)
            return -z if isinstance(t.op,ast.USub) else z
        if isinstance(t,ast.BinOp):
            u,v=convert(t.left),convert(t.right)
            ops={ast.Add:lambda:u+v,ast.Sub:lambda:u-v,ast.Mult:lambda:u*v,
                 ast.Div:lambda:u/v,ast.Pow:lambda:u**v}
            return ops[type(t.op)]()
        if t.func.id in ('abs','log','sqrt'):
            raise ValueError('Режим второй производной рассчитан на гладкие выражения без abs, log и sqrt')
        return getattr(sp,t.func.id)(convert(t.args[0]))

    func=convert(tree)
    d1=sp.diff(func,x)
    d2=sp.diff(d1,x)
    to_expr=lambda d:str(d).replace('E','e')
    f1,B1=compile_expr(to_expr(d1))
    # Оценка |f″|
    M=B1(a,b)
    h=(b-a)/parts
    vals=[abs(f1(a+h*j)) for j in range(parts+1)]
    L=max(1e-12,(max(vals)+M*h/2)*(1+1e-12))
    return L,M,str(d2)


def minimize(f,a,b,eps,L,max_iter=100000):
    if (not all(map(math.isfinite,(a,b,eps,L))) or not a<b or eps<=0
            or L<=0 or max_iter<0 or not math.isfinite(L*(b-a))):
        raise ValueError('Нужны конечные a < b, eps > 0, L > 0 и неотрицательный лимит')
    start=perf_counter()
    ya,yb=f(a),f(b)
    samples=[(a,ya),(b,yb)]
    best,upper=min(samples,key=lambda p:p[1])
    heap=[]
    trace=[]

    def put(l,yl,r,yr):
        rad=L*(r-l)
        df=yl-yr
        if abs(df)>rad+32*math.ulp(max(abs(yl),abs(yr),rad)):
            raise ValueError('Указанная L слишком мала для наблюдаемых значений')
        x=min(r,max(l,l+.5*((r-l)+df/L)))
        low=min(yl,yr,yl+.5*((yr-yl)-rad))
        heapq.heappush(heap,(low,x,l,yl,r,yr))

    put(a,ya,b,yb)
    while upper-heap[0][0]>eps and len(trace)<max_iter:
        low,x,l,yl,r,yr=heap[0]
        if not l<x<r: break # Предел точности
        heapq.heappop(heap)
        y=f(x)
        if y<upper: best,upper=x,y
        samples.append((x,y))
        put(l,yl,x,y)
        put(x,y,r,yr)
        trace.append((len(trace)+1,l,r,x,y,upper,heap[0][0]))
    low=heap[0][0]
    elapsed=perf_counter()-start
    return dict(x=best,value=upper,lower=low,gap=upper-low,
                iterations=len(trace),evaluations=len(samples),ms=elapsed*1000,
                samples=sorted(samples),valleys=[(x,v) for v,x,*_ in heap],
                converged=upper-low<=eps,trace=trace)


def plot(f,a,b,r,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Сетка только для графика
    xs=[a+(b-a)*i/2400 for i in range(2401)]
    fig,ax=plt.subplots(figsize=(10.4,5.3),layout='constrained')
    verts=sorted(set(r['samples']+r['valleys']))
    ax.plot(xs,[f(x) for x in xs],color='#15497d',label='Исходная функция')
    ax.plot(*zip(*verts),color='#d17a24',lw=1.35,label='Итоговая ломаная')
    ax.scatter(*zip(*r['samples']),color='#d17a24',s=9,zorder=3,label='Пробные точки')
    ax.scatter(r['x'],r['value'],color='#b72247',marker='*',s=180,zorder=5,label='Найденный минимум')
    ax.set(xlabel='x',ylabel='f(x)',xlim=(a,b),title='Метод ломаных')
    ax.grid(alpha=.22)
    ax.legend(loc='upper right',framealpha=.95)
    fig.savefig(path,dpi=175)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('function',nargs='?',default='x**2+10*(1-cos(2*pi*x))')
    p.add_argument('a',type=float,nargs='?',default=-2.4)
    p.add_argument('b',type=float,nargs='?',default=2.1)
    p.add_argument('eps',type=float,nargs='?',default=.01)
    p.add_argument('--lipschitz','-L',type=float,help='корректная известная константа Липшица')
    p.add_argument('--second-derivative',action='store_true',help='уточнить L по f′ и границе модуля f″')
    p.add_argument('--max-iter',type=int,default=100000)
    p.add_argument('--plot',default='visualization.png')
    p.add_argument('--trace',help='CSV файл с ходом поиска')
    args=p.parse_args()
    try:
        f,B=compile_expr(args.function)
        if args.second_derivative:
            if args.lipschitz is not None: raise ValueError('Выберите только один режим задания L')
            L,M,d2=second_derivative_bound(args.function,args.a,args.b)
            print(f'f″(x) = {d2}; оценка |f″| ≤ {M:.12g}')
        else:
            L=args.lipschitz if args.lipschitz is not None else B(args.a,args.b)
        r=minimize(f,args.a,args.b,args.eps,L,args.max_iter)
        print(f'L = {L:.12g}')
        print(f'x ≈ {r["x"]:.12g}; f(x) ≈ {r["value"]:.12g}')
        print(f'Нижняя оценка: {r["lower"]:.12g}; разрыв: {r["gap"]:.12g}')
        print(f'Итераций: {r["iterations"]}; вычислений f: {r["evaluations"]}')
        print(f'Время поиска: {r["ms"]:.3f} мс')
        print('Точность достигнута' if r['converged'] else 'Точность НЕ достигнута')
        plot(f,args.a,args.b,r,args.plot)
        print(f'График: {args.plot}')
        if args.trace:
            with open(args.trace,'w',newline='',encoding='utf-8') as fp:
                w=csv.writer(fp)
                w.writerow(('iteration','left','right','x','f(x)','upper','lower'))
                w.writerows(r['trace'])
    except (ValueError,SyntaxError,ArithmeticError,RecursionError) as err:
        p.exit(2,f'Ошибка: {err}\n')
    return 0 if r['converged'] else 1


if __name__=='__main__':
    raise SystemExit(main())
