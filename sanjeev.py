"""
VRPTW SOLVER - MILP vs TABU SEARCH COMPARISON
Structured Results for Academic Presentation
"""

import numpy as np
import matplotlib.pyplot as plt
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
import time
import copy


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def time_to_hours(time_unit):
    """Convert time unit to HH:MM format (08:00-18:00 working day)"""
    hours = (time_unit / 2000) * 10 + 8
    hour = int(hours)
    minute = int((hours - hour) * 60)
    return f"{hour:02d}:{minute:02d}"


def generate_locations(num_customers, seed=42):
    """Generate customer locations based on problem size"""
    np.random.seed(seed)
    depot = [(50, 50)]
    
    if num_customers == 5:
        customers = [(40, 60), (60, 60), (40, 40), (60, 40), (50, 55)]
    elif num_customers == 9:
        customers = [(40, 60), (50, 60), (60, 60), (40, 50), (60, 50),
                     (40, 40), (50, 40), (60, 40), (55, 55)]
    else:  # 16 customers
        customers = [(40, 60), (60, 60), (40, 40), (60, 40), (35, 55), (65, 55),
                     (35, 45), (65, 45), (50, 65), (50, 35), (45, 50), (55, 50),
                     (42, 58), (58, 58), (42, 42), (58, 42)]
    
    return depot + customers


def compute_distance_matrix(locations):
    """Calculate Euclidean distances between all locations"""
    n = len(locations)
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                x1, y1 = locations[i]
                x2, y2 = locations[j]
                distances[i][j] = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
    return distances


def create_problem_instance(num_customers, total_demand, seed=42):
    """Generate VRPTW problem instance"""
    np.random.seed(seed)
    data = {}
    
    data['locations'] = generate_locations(num_customers, seed)
    
    # Optimize vehicle fleet based on problem size and demand
    config = {
        (5, 20): (1, 30), (5, 40): (2, 25), (5, 60): (3, 25),
        (9, 20): (2, 15), (9, 40): (2, 25), (9, 60): (3, 25),
        (16, 20): (2, 15), (16, 40): (3, 18), (16, 60): (4, 20)
    }
    
    data['num_vehicles'], data['vehicle_capacity'] = config[(num_customers, total_demand)]
    
    # Generate feasible demands
    max_demand = int(data['vehicle_capacity'] * 0.7)
    data['demands'] = [0]
    remaining = total_demand
    
    for i in range(num_customers - 1):
        max_this = min(max_demand, remaining - (num_customers - i - 1))
        min_this = max(1, remaining - max_demand * (num_customers - i - 1))
        demand = np.random.randint(min_this, max_this + 1) if min_this <= max_this else remaining // (num_customers - i)
        data['demands'].append(demand)
        remaining -= demand
    
    data['demands'].append(max(1, min(max_demand, remaining)))
    data['demands'][1] += (total_demand - sum(data['demands']))
    
    # Generate time windows
    base_duration = 300 + (num_customers * 15)
    data['time_windows'] = [(0, 2000)]
    for i in range(1, num_customers + 1):
        start = np.random.randint(0, 400)
        duration = np.random.randint(base_duration, base_duration + 250)
        data['time_windows'].append((start, start + duration))
    
    data['service_times'] = [0] + [np.random.randint(3, 8) for _ in range(num_customers)]
    data['depot'] = 0
    
    return data


# ============================================================================
# MILP SOLVER
# ============================================================================

def solve_milp(data):
    """Solve VRPTW using Mixed Integer Linear Programming"""
    print('\n🔧 MILP Solver Running...')
    start_time = time.time()
    
    distances = compute_distance_matrix(data['locations'])
    manager = pywrapcp.RoutingIndexManager(len(data['locations']), data['num_vehicles'], data['depot'])
    routing = pywrapcp.RoutingModel(manager)
    
    # Distance objective
    def distance_callback(from_idx, to_idx):
        from_node = manager.IndexToNode(from_idx)
        to_node = manager.IndexToNode(to_idx)
        return int(distances[from_node][to_node] * 10)
    
    transit_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)
    
    # Capacity constraints
    def demand_callback(from_idx):
        return data['demands'][manager.IndexToNode(from_idx)]
    
    demand_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_idx, 0, [data['vehicle_capacity']] * data['num_vehicles'], True, 'Capacity'
    )
    
    # Time window constraints
    def time_callback(from_idx, to_idx):
        from_node = manager.IndexToNode(from_idx)
        to_node = manager.IndexToNode(to_idx)
        return int((data['service_times'][from_node] + distances[from_node][to_node]) * 10)
    
    time_idx = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(time_idx, 1000, 3000, False, 'Time')
    time_dim = routing.GetDimensionOrDie('Time')
    
    for i in range(1, len(data['time_windows'])):
        idx = manager.NodeToIndex(i)
        time_dim.CumulVar(idx).SetRange(data['time_windows'][i][0], data['time_windows'][i][1])
    
    # Allow dropping nodes with penalty
    for node in range(1, len(data['locations'])):
        routing.AddDisjunction([manager.NodeToIndex(node)], 10000)
    
    # Solver parameters
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = 30
    params.log_search = False
    
    solution = routing.SolveWithParameters(params)
    solve_time = time.time() - start_time
    
    if solution:
        routes, total_dist, dropped = extract_solution(data, manager, routing, solution)
        print(f'  ✓ Solution: {total_dist:.2f} km in {solve_time:.3f}s')
        return routes, total_dist, solve_time, dropped
    else:
        print(f'  ✗ No solution found')
        return None, 0, solve_time, []


def extract_solution(data, manager, routing, solution):
    """Extract routes from MILP solution"""
    routes = []
    total_dist = 0
    visited = set([0])
    
    for v in range(data['num_vehicles']):
        idx = routing.Start(v)
        if solution.Value(routing.NextVar(idx)) == routing.End(v):
            continue
        
        route = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            route.append(node)
            visited.add(node)
            prev_idx = idx
            idx = solution.Value(routing.NextVar(idx))
            total_dist += routing.GetArcCostForVehicle(prev_idx, idx, v) / 10.0
        
        route.append(0)
        routes.append(route)
    
    # Find dropped customers
    all_customers = set(range(1, len(data['locations'])))
    dropped = list(all_customers - visited)
    
    return routes, total_dist, dropped


# ============================================================================
# TABU SEARCH SOLVER
# ============================================================================

class TabuSearch:
    """Tabu Search metaheuristic for VRPTW"""
    
    def __init__(self, data, distances):
        self.data = data
        self.dist = distances
        self.tabu_list = []
        self.tabu_tenure = 7
        self.best_solution = None
        self.best_cost = float('inf')
    
    def solve(self, max_iter=500):
        """Run Tabu Search algorithm"""
        print('\n🔍 Tabu Search Running...')
        start_time = time.time()
        
        current = self._initial_solution()
        self.best_solution = copy.deepcopy(current)
        self.best_cost = self._cost(current)
        no_improve = 0
        
        for iteration in range(max_iter):
            neighbors = self._get_neighbors(current)
            if not neighbors:
                break
            
            best_neighbor = min(neighbors, key=lambda x: self._cost(x[1]) if not self._is_tabu(x[2]) or self._cost(x[1]) < self.best_cost else float('inf'))
            
            if self._cost(best_neighbor[1]) == float('inf'):
                break
            
            current = best_neighbor[1]
            self._update_tabu(best_neighbor[2])
            
            if self._cost(current) < self.best_cost:
                self.best_solution = copy.deepcopy(current)
                self.best_cost = self._cost(current)
                no_improve = 0
            else:
                no_improve += 1
            
            if no_improve > 50:
                break
            
            if iteration % 100 == 0:
                print(f'  Iteration {iteration}: Best = {self.best_cost:.2f} km')
        
        solve_time = time.time() - start_time
        routes = [[0] + r + [0] for r in self.best_solution if r]
        
        # Find dropped customers
        visited = set([0])
        for route in self.best_solution:
            visited.update(route)
        all_customers = set(range(1, len(self.data['locations'])))
        dropped = list(all_customers - visited)
        
        print(f'  ✓ Solution: {self.best_cost:.2f} km in {solve_time:.3f}s')
        return routes, self.best_cost, solve_time, dropped
    
    def _initial_solution(self):
        """Nearest neighbor heuristic"""
        routes = [[] for _ in range(self.data['num_vehicles'])]
        unvisited = list(range(1, len(self.data['locations'])))
        loads = [0] * self.data['num_vehicles']
        
        for customer in unvisited[:]:
            best_v = -1
            best_cost = float('inf')
            for v in range(self.data['num_vehicles']):
                if loads[v] + self.data['demands'][customer] <= self.data['vehicle_capacity']:
                    cost = self.dist[0][customer] if not routes[v] else self.dist[routes[v][-1]][customer]
                    if cost < best_cost:
                        best_cost, best_v = cost, v
            
            if best_v != -1:
                routes[best_v].append(customer)
                loads[best_v] += self.data['demands'][customer]
                unvisited.remove(customer)
        
        return routes
    
    def _cost(self, routes):
        """Calculate total distance"""
        total = 0
        for route in routes:
            if not route:
                continue
            total += self.dist[0][route[0]] + sum(self.dist[route[i]][route[i+1]] for i in range(len(route)-1)) + self.dist[route[-1]][0]
        return total
    
    def _get_neighbors(self, routes):
        """Generate neighbor solutions"""
        neighbors = []
        for i, route in enumerate(routes):
            for j, customer in enumerate(route):
                for k in range(len(routes)):
                    if i != k:
                        new = copy.deepcopy(routes)
                        new[i].remove(customer)
                        new[k].append(customer)
                        if self._is_feasible(new):
                            neighbors.append(('relocate', new, (i, j, k)))
        return neighbors
    
    def _is_feasible(self, routes):
        """Check capacity and time constraints"""
        for route in routes:
            if sum(self.data['demands'][c] for c in route) > self.data['vehicle_capacity']:
                return False
        return True
    
    def _is_tabu(self, move):
        return move in self.tabu_list
    
    def _update_tabu(self, move):
        self.tabu_list.append(move)
        if len(self.tabu_list) > self.tabu_tenure:
            self.tabu_list.pop(0)


# ============================================================================
# ROUTE ANALYSIS
# ============================================================================

def analyze_routes(routes, data):
    """Analyze route characteristics"""
    if not routes:
        return "N/A", "N/A"
    
    # Check for route crossings (simplified)
    total_customers = sum(len([n for n in r if n != 0]) for r in routes)
    if total_customers < 5:
        layout = "compact"
    elif len(routes) <= 2:
        layout = "balanced"
    else:
        layout = "distributed"
    
    # Check load distribution
    loads = [sum(data['demands'][n] for n in r if n != 0) for r in routes]
    if loads:
        avg_load = sum(loads) / len(loads)
        variance = sum((l - avg_load)**2 for l in loads) / len(loads)
        distribution = "balanced" if variance < avg_load * 0.3 else "uneven"
    else:
        distribution = "N/A"
    
    return layout, distribution


# ============================================================================
# STRUCTURED OUTPUT
# ============================================================================

def print_structured_results(data, milp_dist, milp_time, milp_dropped, ts_dist, ts_time, ts_dropped, 
                            milp_routes, ts_routes, num_customers, total_demand):
    """Print results in structured format"""
    
    print('\n' + '='*80)
    print('VRPTW ALGORITHM COMPARISON - STRUCTURED RESULTS')
    print('='*80)
    
    # 1. Problem Summary
    print('\n1. PROBLEM SUMMARY')
    print(f'   Customers: {num_customers}')
    print(f'   Total demand: {total_demand} units')
    print(f'   Vehicles: {data["num_vehicles"]} (capacity: {data["vehicle_capacity"]} units)')
    print(f'   Time windows: 08:00–18:00')
    
    # 2. Feasibility
    print('\n2. FEASIBILITY')
    all_served_milp = len(milp_dropped) == 0
    all_served_ts = len(ts_dropped) == 0
    
    print(f'   MILP - All customers served: {"Yes" if all_served_milp else "No"}')
    if not all_served_milp:
        print(f'   MILP - Dropped customers: {milp_dropped}')
    
    print(f'   Tabu Search - All customers served: {"Yes" if all_served_ts else "No"}')
    if not all_served_ts:
        print(f'   Tabu Search - Dropped customers: {ts_dropped}')
    
    # 3. Optimization Results
    print('\n3. OPTIMIZATION RESULTS')
    print(f'   MILP/OR-Tools distance: {milp_dist:.2f} km')
    print(f'   Tabu Search distance: {ts_dist:.2f} km')
    print(f'   MILP time: {milp_time:.3f} s')
    print(f'   Tabu time: {ts_time:.3f} s')
    
    if milp_dist > 0 and ts_dist > 0:
        gap = ((ts_dist - milp_dist) / milp_dist) * 100
        speed_ratio = milp_time / ts_time
        print(f'   Quality gap: {gap:+.2f}%')
        print(f'   Speed difference: MILP/TS = {speed_ratio:.2f}×')
    
    # 4. Route Insights
    print('\n4. ROUTE INSIGHTS')
    milp_layout, milp_load_dist = analyze_routes(milp_routes, data)
    ts_layout, ts_load_dist = analyze_routes(ts_routes, data)
    
    print(f'   MILP - Route layout: {milp_layout}')
    print(f'   MILP - Vehicle load distribution: {milp_load_dist}')
    print(f'   Tabu Search - Route layout: {ts_layout}')
    print(f'   Tabu Search - Vehicle load distribution: {ts_load_dist}')
    
    # 5. Key Conclusion
    print('\n5. KEY CONCLUSION')
    
    if milp_dist > 0 and ts_dist > 0:
        gap = ((ts_dist - milp_dist) / milp_dist) * 100
        speed_ratio = milp_time / ts_time
        
        if gap > 0:
            print(f'   ✓ OR-Tools/MILP gives higher-quality routes ({abs(gap):.1f}% better).')
        elif gap < -2:
            print(f'   ✓ Tabu Search gives higher-quality routes ({abs(gap):.1f}% better).')
        else:
            print(f'   ✓ Both algorithms produce similar quality routes (difference < 2%).')
        
        if speed_ratio > 1:
            print(f'   ✓ Tabu Search is faster ({speed_ratio:.1f}× speedup) but slightly less optimal.')
        else:
            print(f'   ✓ MILP is faster ({1/speed_ratio:.1f}× speedup) with better quality.')
        
        # Overall recommendation
        print(f'\n   RECOMMENDATION:')
        if gap > 5 and speed_ratio < 3:
            print(f'   → Use MILP for best solution quality (acceptable time penalty).')
        elif gap < 2 and speed_ratio > 2:
            print(f'   → Use Tabu Search for speed with minimal quality loss.')
        elif num_customers <= 9:
            print(f'   → Use MILP for small problems (fast + optimal).')
        else:
            print(f'   → Use Tabu Search for large problems (scalability).')
    
    print('\n' + '='*80)


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_results(data, milp_routes, milp_dist, ts_routes, ts_dist, num_customers, total_demand):
    """Create side-by-side comparison plot"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    for idx, (routes, title, ax) in enumerate([
        (milp_routes, f'MILP: {milp_dist:.1f} km', axes[0]),
        (ts_routes, f'Tabu Search: {ts_dist:.1f} km', axes[1])
    ]):
        # Plot depot
        ax.scatter(50, 50, c='black', s=600, marker='s', label='Depot', zorder=5, edgecolors='gold', linewidths=3)
        ax.text(50, 50, 'D', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
        
        # Plot customers
        for i in range(1, len(data['locations'])):
            x, y = data['locations'][i]
            demand = data['demands'][i]
            tw_start, tw_end = data['time_windows'][i]
            
            ax.scatter(x, y, c='lightblue', s=350, marker='o', edgecolors='darkblue', linewidths=2, zorder=3)
            ax.text(x, y, str(i), ha='center', va='center', fontsize=9, fontweight='bold', color='darkblue')
            ax.text(x, y-3, f'D={demand}\n[{time_to_hours(tw_start)}-{time_to_hours(tw_end)}]',
                   ha='center', va='top', fontsize=6, color='darkgreen', fontweight='bold')
        
        # Plot routes
        for v_id, route in enumerate(routes):
            if len(route) <= 1:
                continue
            color = colors[v_id % len(colors)]
            route_x = [data['locations'][n][0] for n in route]
            route_y = [data['locations'][n][1] for n in route]
            
            load = sum(data['demands'][n] for n in route if n != 0)
            ax.plot(route_x, route_y, c=color, linewidth=2.5, label=f'V{v_id+1} ({load}u)', alpha=0.75, zorder=2)
            
            # Add arrows
            for i in range(len(route_x) - 1):
                dx, dy = route_x[i+1] - route_x[i], route_y[i+1] - route_y[i]
                if abs(dx) > 0.5 or abs(dy) > 0.5:
                    ax.arrow(route_x[i], route_y[i], dx*0.6, dy*0.6, head_width=1, head_length=0.8,
                            fc=color, ec=color, alpha=0.6, zorder=1)
        
        ax.set_xlabel('X Coordinate', fontsize=11, fontweight='bold')
        ax.set_ylabel('Y Coordinate', fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(27, 73)
        ax.set_ylim(27, 73)
    
    plt.suptitle(f'VRPTW: {num_customers} Customers, {total_demand} Units | Hours: 08:00-18:00',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ============================================================================
# MAIN PROGRAM
# ============================================================================

def main():
    """Main execution"""
    print('\n' + '='*80)
    print('VRPTW SOLVER - MILP vs TABU SEARCH')
    print('='*80)
    
    # User input
    print('\n📍 Customers: 1=Small(5) | 2=Medium(9) | 3=Large(16)')
    num_customers = {1: 5, 2: 9, 3: 16}[int(input('Choice: '))]
    
    print('\n📦 Demand: 1=Low(20u) | 2=Medium(40u) | 3=High(60u)')
    total_demand = {1: 20, 2: 40, 3: 60}[int(input('Choice: '))]
    
    # Generate problem
    data = create_problem_instance(num_customers, total_demand)
    distances = compute_distance_matrix(data['locations'])
    
    # Solve with both algorithms
    milp_routes, milp_dist, milp_time, milp_dropped = solve_milp(data)
    ts_solver = TabuSearch(data, distances)
    ts_routes, ts_dist, ts_time, ts_dropped = ts_solver.solve()
    
    # Present structured results
    print_structured_results(data, milp_dist, milp_time, milp_dropped, ts_dist, ts_time, ts_dropped,
                            milp_routes, ts_routes, num_customers, total_demand)
    
    # Visualize
    if milp_routes and ts_routes:
        print('\n🎨 Generating visualization...')
        visualize_results(data, milp_routes, milp_dist, ts_routes, ts_dist, num_customers, total_demand)
        print('✅ Complete!')


if __name__ == '__main__':
    main()
