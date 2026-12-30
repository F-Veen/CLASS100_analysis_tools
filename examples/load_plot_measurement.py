from os import name

from matplotlib import pyplot as plt
import klaas

plt.style.use(klaas.plotting.style_path('Dark_theme'))
db_path=(f'/Users/fleurveen/Desktop/PhD/CLASS100_CHEOPS/'
         f'CLASS100 sweep data/2026-12-17 CLASS100 Sweep.db') # change to local file path


info = klaas.io.load_measurement_info(db_path)
sweeps = klaas.io.load_sweeps(db_path)
selected = {name:sweeps[name] for name in list(sweeps)[28:30]} # select sweeps to plot

# normal plot
fig, ax = plt.subplots()
for name, sweep in selected.items():
    ax.plot(sweep.x, sweep.y, label=name)
ax.legend()
ax.set_xlabel('E/q (eV)')
ax.set_ylabel('cps')
ax.set_ylim(bottom=0)
plt.show()

# normalized plot
fig, ax = plt.subplots()
charge_states=[2,3]
results = klaas.properties.summarise_all(selected)
results = results.merge(info,on='table_name')
print(results['weighted_center'])
for q,(name, sweep) in zip(charge_states,selected.items()):
    sweep_properties=klaas.properties.summarise(sweep.x,sweep.y)
    print(sweep_properties.peak_position*q)
    normalized_counts= sweep.y / sweep_properties.area
    ax.plot((sweep.x )*q, normalized_counts, label=name)
    ax.fill_between(sweep.x*q,0, normalized_counts, alpha=0.5)
ax.legend()
ax.set_xlabel('ion energy (eV)')
ax.set_ylabel('cps (normalized)')
ax.set_ylim(0,1)
plt.show()
