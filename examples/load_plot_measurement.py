from matplotlib import pyplot as plt
import klaas

plt.style.use(klaas.plotting.style_path('Dark_theme'))
db_path=(f'/Users/fleurveen/Desktop/PhD/CLASS100_CHEOPS/'
         f'CLASS100 sweep data/2026-12-17 CLASS100 Sweep.db') # change to local file path


info = klaas.io.load_measurement_info(db_path)
sweeps = klaas.io.load_sweeps(db_path)
first5 = {name:sweeps[name] for name in list(sweeps)[8:10]}
fig, ax = plt.subplots()

for name, sweep in first5.items():
    ax.plot(sweep.x, sweep.y, label=name)
ax.legend()
plt.show()
