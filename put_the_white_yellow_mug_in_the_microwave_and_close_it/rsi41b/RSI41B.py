"""RSI41B: post-grasp cavity perception and efficient prefix, full 2000-step RGB-D-only policy. Object geometry comes exclusively from public observations."""
import math

TOTAL_ACTION_BUDGET = 540
robot = get_robot_state()
frame, embodiment = robot.base_frame, robot.embodiment
control = {'ticks': 0, 'stopped': False, 'gripper': 1.0, 'phase': 'observe', 'planning_columns': [], 'recognized_clouds': {}, 'cloud_history': [], 'cloud_version': 0, 'plan_version': 0}
result = {'status': 'not_started', 'motions': [], 'perception': [], 'attempts': [],
          'branch':'branch_b', 'information_setting': {'task_object_CAD': False, 'object_state_truth': False,
                                  'public_RGBD': True, 'robot_self_model_and_calibration': True}}



ROBOT_HAND_VERTICES = [[-0.031635918, -0.000578733, 0.005973075], [-0.031597503, -0.001986504, 0.001152931], [-0.028010866, 0.041784301, -0.006396402], [-0.025980987, 0.075769715, -0.005082233], [-0.02527036, 0.082065113, 0.005197041], [-0.024650248, 0.076668002, -0.006932126], [-0.024495253, 0.085892349, -0.001832729], [-0.023555784, 0.091166317, 0.00460792], [-0.02302609, 0.092896864, 0.009876862], [-0.022761129, 0.080174364, -0.006909539], [-0.022732778, 0.085434474, -0.004120332], [-0.021822143, 0.095441706, 0.021756364], [-0.021324959, 0.090926901, 0.000979802], [-0.020657644, 0.094667912, 0.009537985], [-0.019229222, 0.097260572, 0.050588429], [-0.019066794, 0.097697139, 0.024627481], [-0.018448681, 0.092015527, 0.058393169], [-0.018192638, 0.099517941, 0.043814171], [-0.017510375, -0.097907618, 0.051666163], [-0.01725466, -0.090700313, 0.06308201], [-0.017053667, -0.09552478, 0.022121202], [-0.016994849, 0.099362858, 0.054114785], [-0.016812237, -0.0875329, -0.001206452], [-0.016804168, -0.091906123, 0.006295485], [-0.016767239, 0.090252206, 0.064332202], [-0.016632145, -0.098553985, 0.054733936], [-0.016532693, -0.082236275, -0.005118109], [-0.016045524, 0.093209259, 0.063616872], [-0.016013131, -0.099628635, 0.049301431], [-0.015471708, -0.090706326, 0.065190099], [-0.014623098, 0.100168213, 0.055734918], [-0.014617026, -0.093441695, 0.064500049], [-0.014421957, 0.091276459, 0.065689735], [-0.014017116, -0.100091122, 0.056026947], [-0.012987929, -0.092495754, 0.065711945], [-0.012566711, 0.093712494, 0.06516847], [-0.009323869, -0.099982642, 0.0584892], [-0.004494388, 0.100425877, 0.058119092], [-0.003636815, -0.08358591, -0.024606258], [-0.003616771, -0.101157814, -0.012610325], [-0.003429556, -0.102597848, -0.008964296], [-0.003215091, -0.087765984, -0.023884393], [-0.001616729, 0.097471058, 0.062307335], [-0.001500148, -0.04586985, -0.025924802], [-0.000867829, -0.082548469, -0.0258702], [-0.000833771, 0.080259971, -0.007321717], [-0.000626994, -0.087974742, -0.024961604], [-0.000505639, -0.092945315, 0.065953106], [-0.000337323, 0.08656162, -0.004163281], [-0.000314131, 0.094615348, 0.007574658], [-0.000173406, 0.090995036, 0.000576784], [-0.000112569, 0.092808492, 0.065962151], [-4.1084e-05, -0.10398972, 0.005690876], [-1.7273e-05, -0.103742696, -0.009199305], [-1.5947e-05, 0.098496065, 0.027081793], [3.181e-05, -0.09945143, -0.017161205], [0.000469602, -0.096655883, 0.063078359], [0.001190589, -0.100301482, 0.058623131], [0.00184279, -0.084002309, -0.025524901], [0.001917436, -0.045519941, -0.025659434], [0.003076002, -0.087972894, -0.023978725], [0.00349477, -0.102715641, -0.008029341], [0.003602126, -0.10119468, -0.012627636], [0.003810338, -0.082966186, -0.024449335], [0.009941547, 0.100034736, 0.058340795], [0.012505684, -0.100187518, 0.05689415], [0.013138735, -0.094062887, 0.064683184], [0.013424811, -0.091927007, 0.065731309], [0.013539581, 0.092672139, 0.06568788], [0.015396897, 0.092905588, 0.064556271], [0.015550924, 0.100199789, 0.054672599], [0.015718378, -0.091779575, 0.064912535], [0.015804905, -0.099416263, 0.054970272], [0.016218385, 0.100285217, 0.045869768], [0.016230108, -0.099537522, 0.051584091], [0.016558219, -0.085132174, -0.003872736], [0.016734907, 0.090128921, 0.064431861], [0.016955528, -0.091602914, 0.005562833], [0.017033163, -0.096802257, 0.030322038], [0.017129453, 0.099067219, 0.054305159], [0.017134251, -0.089271225, 0.063614391], [0.017585102, -0.09740705, 0.051984645], [0.017607164, -0.093847573, 0.058448486], [0.018555859, 0.094601944, 0.056617286], [0.019268826, 0.098493569, 0.044941738], [0.019802047, 0.09701106, 0.020913975], [0.020670876, 0.093691841, 0.043308292], [0.02134259, 0.094333127, 0.008942007], [0.021482904, 0.091794685, 0.002684128], [0.022314286, 0.088249974, -0.0019332], [0.022376979, 0.083355196, -0.005526113], [0.022707801, 0.093735553, 0.014340023], [0.022959098, 0.077901378, -0.007399039], [0.023869157, 0.090401404, 0.004368237], [0.024515167, 0.08170259, -0.005051423], [0.024729386, 0.085740104, -0.001231694], [0.02481675, 0.074377544, -0.0071557], [0.025447942, 0.081180505, 0.003500605], [0.026034305, 0.075297579, -0.005030848], [0.028015081, 0.042042349, -0.006349604], [0.031589791, -0.000558518, 0.006214227], [0.031615783, -0.001860857, 0.001179706]]
ROBOT_FINGER_VERTICES = [[-0.010479453, 0.016101561, 0.018988166], [-0.010401266, 0.02630941, 0.00016651], [-0.01038885, 0.025220269, 0.01918762], [-0.010387184, 0.002534183, 0.000131696], [-0.008841175, 0.01391758, 0.050589357], [-0.008730396, -2.3525e-05, 0.036164846], [-0.008622936, -5.6802e-05, 0.050952822], [-0.00777838, 0.014218212, 0.052365921], [-0.005481417, -9.1121e-05, 0.05372471], [-0.00527792, 0.014293112, 0.053849034], [0.005839826, 0.014274294, 0.053803451], [0.006138018, -2.0603e-05, 0.053577621], [0.008616076, 0.013988716, 0.051327914], [0.008692774, -0.000132643, 0.050166227], [0.010359962, 0.026403382, 0.000154629], [0.01040047, 0.02525341, 0.019036589], [0.010448623, 0.002583305, 0.000146801], [0.010494819, 0.015102643, 0.01843559]]


ROBOT_LINK6_MODEL={"source": "Robot self-model only: robosuite panda robot.xml and link6.stl", "chain": [{"pos": [0.0, 0.0, 0.333], "quat": [1.0, 0.0, 0.0, 0.0]}, {"pos": [0.0, 0.0, 0.0], "quat": [0.707107, -0.707107, 0.0, 0.0]}, {"pos": [0.0, -0.316, 0.0], "quat": [0.707107, 0.707107, 0.0, 0.0]}, {"pos": [0.0825, 0.0, 0.0], "quat": [0.707107, 0.707107, 0.0, 0.0]}, {"pos": [-0.0825, 0.384, 0.0], "quat": [0.707107, -0.707107, 0.0, 0.0]}, {"pos": [0.0, 0.0, 0.0], "quat": [0.707107, 0.707107, 0.0, 0.0]}, {"pos": [0.088, 0.0, 0.0], "quat": [0.707107, 0.707107, 0.0, 0.0]}], "link6_vertices": [[-0.04800514504313469, -0.0031640217639505863, -0.014747349545359612], [-0.0469512902200222, -0.0014083124697208405, 0.029664067551493645], [-0.04693380370736122, 0.010731840506196022, -0.01483427919447422], [-0.046708762645721436, 0.007899791933596134, 0.028003357350826263], [-0.044623322784900665, -0.01642472669482231, 0.02837768755853176], [-0.04391944408416748, -0.019758740440011024, -0.014745030552148819], [-0.04301087558269501, 0.020195161923766136, 0.027855444699525833], [-0.04036758467555046, 0.014930284582078457, 0.03545672073960304], [-0.04036691412329674, 0.026330741122364998, -0.014752442948520184], [-0.039733368903398514, -0.010685916990041733, 0.03740617260336876], [-0.03761853277683258, -0.028322866186499596, 0.028483957052230835], [-0.035868555307388306, 0.005668755155056715, 0.042116884142160416], [-0.03511891886591911, -0.033151187002658844, -0.014812353067100048], [-0.034979432821273804, 0.03142459690570831, 0.028509709984064102], [-0.031782593578100204, -0.025373604148626328, 0.03874998912215233], [-0.03145480155944824, 0.029034340754151344, 0.03579290583729744], [-0.02999332919716835, -0.03595830500125885, 0.029048092663288116], [-0.028926357626914978, 0.038944654166698456, -0.014661005698144436], [-0.02761589176952839, 0.02141116000711918, 0.04383460059762001], [-0.025172755122184753, 0.04027676209807396, 0.022045811638236046], [-0.024987664073705673, -0.04124151170253754, -0.0147438645362854], [-0.023699158802628517, 0.007573981303721666, 0.050650738179683685], [-0.02322525903582573, 0.039426807314157486, 0.031264081597328186], [-0.02239697426557541, -0.01188383623957634, 0.05105921998620033], [-0.020125212147831917, -0.043108001351356506, 0.021210867911577225], [-0.018070349469780922, 0.034710656851530075, 0.04054912552237511], [-0.017131518572568893, -0.03545670211315155, 0.04068312793970108], [-0.015126164071261883, 0.020082125440239906, 0.052653320133686066], [-0.01451322715729475, -0.04290641099214554, 0.031952518969774246], [-0.01091664470732212, -0.04710652306675911, -0.014281406067311764], [-0.009168077260255814, -0.04658660665154457, 0.021676653996109962], [-0.007399789988994598, -0.02372443862259388, 0.05414779484272003], [-0.005127680022269487, 0.024062925949692726, 0.05441811680793762], [0.01505108643323183, 0.02408519759774208, 0.056205980479717255], [0.015562450513243675, -0.024033524096012115, 0.05630863085389137], [0.04044605419039726, 0.018832746893167496, 0.05552871152758598], [0.043445885181427, -0.017818821594119072, 0.055119436234235764], [0.05282771587371826, -0.051188815385103226, 0.03175406903028488], [0.05359738692641258, -0.05118681490421295, -0.03105871006846428], [0.05564170703291893, 0.07945302873849869, 0.01223506685346365], [0.057759590446949005, 0.08127821981906891, 0.0003541141049936414], [0.059884678572416306, 0.0802144706249237, -0.015543513931334019], [0.06233859062194824, 0.07781445235013962, 0.02407779172062874], [0.06565465778112411, 0.08133355528116226, 0.013334743678569794], [0.06715837121009827, 0.08168089389801025, -0.007440765853971243], [0.07007678598165512, 0.07614552974700928, -0.0309477299451828], [0.07431790977716446, 0.07476779818534851, 0.0339185930788517], [0.07731380313634872, 0.07960822433233261, -0.023508740589022636], [0.07825084030628204, 0.07950890809297562, 0.024287141859531403], [0.08237132430076599, 0.07267171889543533, -0.036208782345056534], [0.08244594931602478, -0.05138847231864929, -0.04398505762219429], [0.0833345577120781, 0.02039194479584694, -0.04340335726737976], [0.08402450382709503, -0.051216475665569305, 0.04403350502252579], [0.0860619992017746, 0.0494970865547657, -0.040907397866249084], [0.08683063089847565, 0.0767536535859108, -0.02905084751546383], [0.08852533251047134, 0.07675829529762268, 0.027980824932456017], [0.09008347243070602, 0.0715223178267479, 0.03613409027457237], [0.09538357704877853, 0.07033713907003403, -0.03567207232117653], [0.09620951116085052, -0.0512225367128849, 0.04331516474485397], [0.09667772054672241, 0.014293725602328777, -0.04324353486299515], [0.09712974727153778, -0.05120008811354637, -0.043143387883901596], [0.09959778189659119, 0.04858942702412605, 0.039292383939027786], [0.10001298040151596, 0.07525097578763962, 0.02412344142794609], [0.10009974241256714, 0.07522797584533691, -0.023901499807834625], [0.10243730992078781, 0.06808838248252869, 0.033797621726989746], [0.1034218892455101, 0.042109787464141846, -0.03890884295105934], [0.10358476638793945, 0.06555993854999542, -0.03387775644659996], [0.10387733578681946, 0.012659349478781223, 0.041045382618904114], [0.10868441313505173, 0.07408422976732254, -0.011412493884563446], [0.1091582328081131, -0.051198579370975494, -0.03884710744023323], [0.10949071496725082, 0.01067715510725975, -0.03842167556285858], [0.1098078265786171, 0.046043943613767624, 0.03507706895470619], [0.1099795401096344, 0.06809243559837341, -0.027204124256968498], [0.11056654155254364, 0.06775890290737152, 0.026950513944029808], [0.11139760166406631, 0.07229660451412201, 0.015605497173964977], [0.11219263821840286, -0.05119871720671654, 0.03719225898385048], [0.11293948441743851, 0.0455499067902565, -0.03317546099424362], [0.11385630071163177, 0.07043377310037613, -0.01602083258330822], [0.1139213964343071, 0.01936722733080387, 0.0353819914162159], [0.11711102724075317, 0.020644834265112877, -0.03289002552628517], [0.11762547492980957, 0.0590653158724308, -0.024897748604416847], [0.11802337318658829, 0.06840485334396362, 0.008845783770084381], [0.11885715276002884, 0.052365534007549286, 0.02657788246870041], [0.12010972201824188, 0.04262460768222809, -0.02735472284257412], [0.12024465203285217, 0.0662970021367073, -0.006878814660012722], [0.12127663195133209, 0.06327648460865021, -0.015132347121834755], [0.12138029932975769, 0.06309869140386581, 0.015205399133265018], [0.12145311385393143, 0.018447672948241234, 0.028661910444498062], [0.1223469153046608, -0.051199864596128464, -0.027866166085004807], [0.12399441748857498, -0.05119747295975685, 0.02545798569917679], [0.12436811625957489, 0.04872685298323631, -0.018194910138845444], [0.12476354092359543, 0.04340267553925514, 0.019518693909049034], [0.12586070597171783, 0.020175287500023842, -0.022235557436943054], [0.12626542150974274, 0.05841914564371109, -0.0002447302103973925], [0.12732939422130585, 0.017964649945497513, 0.019311072304844856], [0.128215029835701, 0.04997071623802185, 0.005706037860363722], [0.12907937169075012, 0.04529563710093498, -0.0066316695883870125], [0.12933628261089325, -0.051196616142988205, 0.01563023403286934], [0.12987357378005981, -0.051199428737163544, -0.01432191301137209], [0.13134798407554626, 0.00939642358571291, -0.007997564971446991], [0.13142119348049164, 0.021852847188711166, 0.00624909158796072], [0.13220776617527008, -0.05119945853948593, 0.001350041595287621]], "hand_pos": [0.0, 0.0, 0.1065], "hand_quat": [0.924, 0.0, 0.0, -0.383], "tcp_hand_offset": [0, 0, 0.097]}

def self_rotation(quaternion):
    norm=math.sqrt(sum(float(v)*float(v) for v in quaternion));w,x,y,z=[float(v)/norm for v in quaternion]
    return [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]


def self_compose(rotation,position,local_rotation,local_position):
    r=[[sum(rotation[i][k]*local_rotation[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    p=[position[i]+sum(rotation[i][k]*local_position[k] for k in range(3)) for i in range(3)]
    return r,p


def self_fk(joints):
    rotation=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]];position=[0.,0.,0.];link6=None
    for i,node in enumerate(ROBOT_LINK6_MODEL['chain']):
        rotation,position=self_compose(rotation,position,self_rotation(node['quat']),node['pos'])
        a=float(joints[i]);c,s=math.cos(a),math.sin(a)
        rotation,position=self_compose(rotation,position,[[c,-s,0.],[s,c,0.],[0.,0.,1.]],[0.,0.,0.])
        if i==5:link6=(rotation,position)
    rotation,position=self_compose(rotation,position,self_rotation(ROBOT_LINK6_MODEL['hand_quat']),ROBOT_LINK6_MODEL['hand_pos'])
    tcp=[position[i]+sum(rotation[i][j]*ROBOT_LINK6_MODEL['tcp_hand_offset'][j] for j in range(3)) for i in range(3)]
    return link6,tcp,rotation


def link6_scene_clear(joints):
    scene=control.get('link6_scene')
    if not scene:return True
    (rotation,position),tcp,unused=self_fk(joints)
    vertices=[[position[i]+sum(rotation[i][j]*p[j] for j in range(3)) for i in range(3)] for p in ROBOT_LINK6_MODEL['link6_vertices']]
    axes=support_axes()
    for obstacle in scene:
        # Separating-axis projections of the own-link convex hull and the
        # observed obstacle prism. Eight-mm buffer covers depth/FK tolerance.
        separated=False
        for axis in axes+obstacle.get('extra_axes',[]):
            a=[sum(float(p[i])*axis[i] for i in range(3)) for p in vertices]
            b=[sum(float(p[i])*axis[i] for i in range(3)) for p in obstacle['vertices']]
            if max(a)<min(b)-.008 or min(a)>max(b)+.008:separated=True;break
        if not separated:
            audit=result.setdefault('link6_ik_rejections',{'count':0,'examples':[]});audit['count']+=1
            if len(audit['examples'])<12:audit['examples'].append({'step':control['ticks'],'phase':control['phase'],'observed_obstacle':obstacle['role'],'tcp':tcp})
            return False
    return True


def update_link6_scene(protected,door):
    obstacles=[]
    for obj in protected:
        obstacles.append({'role':obj['query'],'vertices':[[x,y,z] for x in obj['box'][0] for y in obj['box'][1] for z in obj['box'][2]]})
    if door is not None:
        fit=fit_observed_vertical_plane(door)
        if fit is not None:
            count,tangent,normal,points=fit
            u=[sum(float(p[i])*tangent[i] for i in range(2)) for p in points];v=[sum(float(p[i])*normal[i] for i in range(2)) for p in points]
            # Plane thickness comes from accepted surface variation plus sensor margin.
            ub=[quantile(u,.01),quantile(u,.99)];vb=[quantile(v,.01)-.006,quantile(v,.99)+.006];zb=[quantile([p[2] for p in points],.01),quantile([p[2] for p in points],.99)]
            vertices=[[a*tangent[0]+b*normal[0],a*tangent[1]+b*normal[1],z] for a in ub for b in vb for z in zb]
            obstacles.append({'role':'observed_door_panel','vertices':vertices,'extra_axes':[tangent+[0.],normal+[0.]]})
    control['link6_scene']=obstacles




def distance(a, b):
    return math.sqrt(sum((float(a[i])-float(b[i]))**2 for i in range(len(a))))


def quantile(values, q):
    ordered = sorted(float(v) for v in values)
    return ordered[int(q*(len(ordered)-1))]


def bounds(points):
    return [[quantile([p[i] for p in points], .02), quantile([p[i] for p in points], .98)] for i in range(3)]


def summary(obj):
    return {key: obj[key] for key in ('box', 'center', 'query', 'camera', 'score')}


def publish_cloud(obj, role):
    aliases={'lift_verification':'cup','initial_door_geometry':'door','carry_door_geometry':'door'}
    key=aliases.get(role,role)
    control['cloud_version']+=1
    cloud={'points':obj['points'],'observed_step':obj.get('observed_step',control['ticks']),'version':control['cloud_version'],'camera':obj['camera'],'role':key,'recognized_name':obj['query'],'score':obj['score']}
    control['recognized_clouds'][key]=cloud
    control['cloud_history'].append(cloud)


def observe_region(queries, role, camera='agentview'):
    options = []
    audit = {'role': role, 'camera': camera, 'candidates': []}
    result['perception'].append(audit)
    for query in queries:
        found = segment_text(camera, query)
        if not found.ok:
            continue
        for mask in found.segmentations:
            cloud = mask_to_point_cloud(mask, camera, target_frame=frame)
            row = {'query': query, 'score': float(mask.score), 'point_count': len(cloud.points)}
            audit['candidates'].append(row)
            if float(mask.score) < .02 or len(cloud.points) < 40:
                continue
            box = bounds(cloud.points)
            center = [quantile([p[i] for p in cloud.points], .5) for i in range(3)]
            row.update(box=box, center=center)
            if role in ('carry_door_geometry', 'initial_door_geometry', 'door') and control.get('observed_appliance') is not None:
                reference = control['observed_appliance']['box']
                gap = math.sqrt(sum(max(0., reference[i][0]-box[i][1], box[i][0]-reference[i][1])**2 for i in range(3)))
                observed_span = max(reference[i][1]-reference[i][0] for i in range(3))
                row['observed_attachment_gap_m'] = gap
                if gap > .60*observed_span:
                    row['rejected'] = 'not_adjacent_to_observed_appliance'
                    continue
                panel_span = max(box[i][1]-box[i][0] for i in range(2))
                if panel_span < .50*observed_span:
                    row['rejected'] = 'narrow_control_panel_instead_of_door'
                    continue
                if role in ('carry_door_geometry','initial_door_geometry'):
                    outside = sum(any(float(p[i]) < reference[i][0]-.010 or float(p[i]) > reference[i][1]+.010 for i in range(2)) for p in cloud.points)/len(cloud.points)
                    row['outside_observed_housing_fraction'] = outside
                    if outside < .15:
                        row['rejected'] = 'housing_surface_instead_of_open_panel'
                        continue
            options.append({'mask': mask, 'points': cloud.points, 'box': box, 'center': center, 'observed_step':control['ticks'],
                            'query': query, 'camera': camera, 'score': float(mask.score)})
    options.sort(key=lambda obj: -obj['score'])
    if not options:return None
    chosen=options[0]
    audit['selected']=summary(chosen)
    publish_cloud(chosen,role)
    return chosen


def tick(joints):
    if control['stopped'] or control['ticks'] >= TOTAL_ACTION_BUDGET:
        return False
    output = step(RobotAction(arms={'primary': ArmCommand('joint_position', list(joints),
                  gripper_position=control['gripper'], embodiment=embodiment)}))
    control['ticks'] += 1
    if output.terminated or output.truncated or not output.ok:
        control['stopped'] = True
        result['native_stop'] = {'ok': bool(output.ok), 'terminated': bool(output.terminated), 'truncated': bool(output.truncated)}
    return not control['stopped']


def grip(opened):
    control['gripper'] = 1.0 if opened else 0.0
    for unused in range(12):
        if not tick(get_robot_state().joint_positions['primary']):
            return False
    return True


def quaternion_step(first, second, maximum=.15):
    a = [float(v) for v in first]
    b = [float(v) for v in second]
    if sum(a[i]*b[i] for i in range(4)) < 0:
        b = [-v for v in b]
    angle = 2*math.acos(max(-1.0, min(1.0, sum(a[i]*b[i] for i in range(4)))))
    fraction = min(1.0, maximum/max(angle, .000001))
    q = [(1-fraction)*a[i]+fraction*b[i] for i in range(4)]
    norm = math.sqrt(sum(v*v for v in q))
    return [v/norm for v in q]


def ik_acceptable(answer, tolerance=.012):
    if not answer.ok:
        return False
    errors = answer.diagnostics or {}
    return (float(errors.get('position_error_m', 0)) <= tolerance
            and float(errors.get('orientation_error_rad', 0)) <= .13 and link6_scene_clear(answer.joint_positions))


original_ik_tool=solve_ik


def solve_ik(pose,seed_joints=None):
    seed=list(get_robot_state().joint_positions['primary'] if seed_joints is None else seed_joints)
    first=original_ik_tool(pose,seed_joints=seed)
    if not control.get('link6_scene') or ik_acceptable(first):return first
    options=[]
    for joint in (2,0,6):
        for delta in (-.35,.35):
            proposal=list(seed);proposal[joint]+=delta
            answer=original_ik_tool(pose,seed_joints=proposal)
            if ik_acceptable(answer):options.append((distance(answer.joint_positions,seed),answer))
    if not options:return first
    options.sort(key=lambda item:item[0]);chosen=options[0][1]
    audit=result.setdefault('local_ik_reseeding',{'accepted':0,'examples':[]});audit['accepted']+=1
    if len(audit['examples'])<12:audit['examples'].append({'step':control['ticks'],'phase':control['phase'],'joint_change_norm':options[0][0]})
    return chosen


def strict_columns(protected, footprint, down):
    # Robot hand bounding radius is a self-model approximation. Held dimensions
    # are measured from the grasp-time cloud; no object CAD or goal site sizes.
    return [{'xy': [[obj['box'][i][0]-footprint, obj['box'][i][1]+footprint] for i in range(2)],
             'ceiling': obj['box'][2][1]+down+.015} for obj in protected]


def segment_hits(start, finish, column):
    if 'polytopes' in column:
        return any(polytope_segment_hits(start,finish,p) for p in column['polytopes'])
    if 'axes' in column:
        origin, axes = column['origin'], column['axes']
        start = [sum((start[i]-origin[i])*axis[i] for i in range(2)) for axis in axes]+[start[2]]
        finish = [sum((finish[i]-origin[i])*axis[i] for i in range(2)) for axis in axes]+[finish[2]]
    enter, leave = 0.0, 1.0
    intervals = column['xy']+[[-100., column['ceiling']]]
    for i in range(3):
        delta = finish[i]-start[i]
        low, high = intervals[i]
        if abs(delta) < .000001:
            if start[i] < low or start[i] > high:
                return False
        else:
            first, second = (low-start[i])/delta, (high-start[i])/delta
            enter, leave = max(enter, min(first, second)), min(leave, max(first, second))
            if enter > leave:
                return False
    return True


def clear_segment(start, finish, columns):
    return not any(segment_hits(start, finish, column) for column in columns)


def move(position, quaternion, phase, columns, tolerance=.012):
    control['phase'], control['planning_columns'] = phase, columns
    row = {'phase': phase, 'target': list(position), 'start_step': control['ticks']}
    result['motions'].append(row)
    origin = list(get_robot_state().end_effector_poses['primary'].position)
    control['active_target']=list(position)
    if not control.get('transit_active'):
        control['planned_route']=[list(origin),list(position)]
        control['route_status']='LOCAL LINE; LIVE CHECK'
        control['plan_version']+=1
    direction = [position[i]-origin[i] for i in range(3)]
    line_length = math.sqrt(sum(v*v for v in direction))
    unit = [v/max(line_length, .000001) for v in direction]
    best, last_progress = 100., control['ticks']
    best_position,best_angle=100.,100.
    progress_key=(phase,tuple(round(float(v),4) for v in position))
    persistent=control.setdefault('motion_progress',{})
    if phase in ('carry_to_front','insert_cup') and progress_key in persistent:
        best_position,best_angle,last_progress=persistent[progress_key]
    while not control['stopped'] and control['ticks'] < TOTAL_ACTION_BUDGET:
        current = get_robot_state()
        measured = current.end_effector_poses['primary']
        error = distance(measured.position, position)
        alignment = abs(sum(float(measured.quaternion_wxyz[i])*float(quaternion[i]) for i in range(4)))
        goal_alignment=math.cos(.5*math.pi/180.) if phase=='orient_held_cup_for_entry' else .998
        if error <= tolerance and alignment >= goal_alignment:
            row.update(arrived=True, end_step=control['ticks'], error_m=error, orientation_error_degrees=2*math.acos(max(-1.,min(1.,alignment)))*180/math.pi)
            return True
        angle=2.*math.acos(max(-1.,min(1.,alignment)))
        if error<best_position-.0005 or (alignment<goal_alignment and angle<best_angle-.003):
            best_position=min(best_position,error)
            best_angle=min(best_angle,angle)
            last_progress=control['ticks']
        if phase in ('carry_to_front','insert_cup'):persistent[progress_key]=(best_position,best_angle,last_progress)
        if control['ticks']-last_progress >= 100:
            row.update(arrived=False, reason='motion_stagnated_replan', end_step=control['ticks'], error_m=error, orientation_alignment=alignment, measured_position=list(measured.position))
            return False
        along = sum((float(measured.position[i])-origin[i])*unit[i] for i in range(3))
        careful=phase.startswith('preopen') or phase.startswith('post_open') or phase in ('grasp_precontact','grasp_contact','test_lift','lower_cup','door_contact','door_push')
        advance = min(line_length, max(0., along)+(.012 if careful else .025))
        waypoint = [origin[i]+advance*unit[i] for i in range(3)] if line_length > .000001 else list(position)
        segment_clear=clear_escape_segment(list(measured.position),waypoint,columns) if phase=='held_geometry_retreat' else clear_segment(list(measured.position),waypoint,columns)
        if not segment_clear:
            row.update(arrived=False, reason='protected_region_precheck', end_step=control['ticks'])
            return False
        q = quaternion_step(measured.quaternion_wxyz, quaternion,.15 if careful else .30)
        solved = solve_ik(Pose(waypoint, q, frame), seed_joints=current.joint_positions['primary'])
        if not ik_acceptable(solved):
            row.update(arrived=False, reason='ik_rejected', diagnostics=solved.diagnostics, end_step=control['ticks'])
            return False
        joints = current.joint_positions['primary']
        delta = [float(solved.joint_positions[i])-float(joints[i]) for i in range(len(joints))]
        scale = min(1.0, .10/max(.000001, max(abs(v) for v in delta)))
        request = [float(joints[i])+scale*delta[i] for i in range(len(joints))]
        if control.get('link6_scene') and any(not link6_scene_clear([float(joints[i])+fraction*(request[i]-float(joints[i])) for i in range(len(joints))]) for fraction in (.25,.5,.75,1.)):
            row.update(arrived=False,reason='link6_swept_precheck',end_step=control['ticks']);return False
        if control.get('link6_scene'):
            actual_start=list(measured.position)
            for fraction in (.25,.5,.75,1.):
                intermediate=[float(joints[i])+fraction*(request[i]-float(joints[i])) for i in range(len(joints))]
                unused,predicted_tcp,unused_rotation=self_fk(intermediate)
                safe=clear_escape_segment(actual_start,predicted_tcp,columns) if phase=='held_geometry_retreat' else clear_segment(actual_start,predicted_tcp,columns)
                if not safe:
                    row.update(arrived=False,reason='joint_motion_precheck',end_step=control['ticks']);return False
                actual_start=predicted_tcp
        if not tick(request):
            break
        if phase in ('carry_to_front','insert_cup') and control.get('held_tracking') and control['ticks']-control['held_tracking']['step']>=10:
            row.update(arrived=False,reason='refresh_carried_RGBD',end_step=control['ticks']);return False
    row.update(arrived=False, reason='episode_ended_or_budget', end_step=control['ticks'])
    return False


def planar_route(start, target, columns, height):
    nodes = [start[:2], target[:2]]
    for column in columns:
        if column['ceiling'] < height:
            continue
        x, y = column['xy']
        for a in (x[0]-.030, x[1]+.030):
            for b in (y[0]-.030, y[1]+.030):
                xy = [a, b]
                if 'axes' in column:
                    xy = [column['origin'][i]+a*column['axes'][0][i]+b*column['axes'][1][i] for i in range(2)]
                point = xy+[height]
                if clear_segment(point, point, columns):
                    nodes.append(xy)
    costs = [1000. for unused in nodes]
    parents = [-1 for unused in nodes]
    visited = []
    costs[0] = 0.
    for unused in nodes:
        remaining = [i for i in range(len(nodes)) if i not in visited]
        index = min(remaining, key=lambda i: costs[i])
        if costs[index] >= 1000.:
            return None
        if index == 1:
            path = []
            while index != 0:
                path.append(nodes[index]+[height])
                index = parents[index]
            return list(reversed(path))
        visited.append(index)
        for j in remaining:
            if j == index or not clear_segment(nodes[index]+[height], nodes[j]+[height], columns):
                continue
            cost = costs[index]+distance(nodes[index], nodes[j])
            if cost < costs[j]:
                costs[j], parents[j] = cost, index
    return None


def polytope_section(polytope,height,padding=.020):
    polygon=[[-2.,-2.],[2.,-2.],[2.,2.],[-2.,2.]]
    for slab in polytope['slabs']:
        x,y,z=slab['axis'];norm=math.sqrt(x*x+y*y)
        for sign,bound in ((1.,slab['high']),(-1.,-slab['low'])):
            a,b=sign*x,sign*y;limit=bound-sign*z*height+padding*norm
            if norm<1e-9:
                if limit<0:return []
                continue
            output=[]
            for index,p in enumerate(polygon):
                q=polygon[(index+1)%len(polygon)];dp=a*p[0]+b*p[1]-limit;dq=a*q[0]+b*q[1]-limit
                if dp<=1e-10:output.append(p)
                if (dp<0 and dq>0) or (dp>0 and dq<0):
                    t=dp/(dp-dq);output.append([p[i]+t*(q[i]-p[i]) for i in range(2)])
            polygon=output
            if not polygon:return []
    return polygon


def spatial_visibility_graph(start,target,columns):
    heights=[target[2]+.008,start[2]+.008,.5*(start[2]+target[2]),target[2]+.030,target[2]+.060]
    heights+= [c['ceiling']+.020 for c in columns]
    components=control.get('transport_support_components',[robot_hand_offsets(get_robot_state().end_effector_poses['primary'].quaternion_wxyz)])
    lowest=min(quantile([p[2] for p in points],.02) if index==0 and len(components)>1 else min(p[2] for p in points) for index,points in enumerate(components))
    minimum=control.get('observed_table_support',0.)-lowest+.005
    heights += [target[2],target[2]-.010,target[2]-.020,target[2]-.040,minimum+.005]
    heights=sorted(set(round(float(h),5) for h in heights if h>=minimum))
    nodes=[list(start),list(target)];seen={tuple(round(x,4) for x in p) for p in nodes}
    def add(p):
        key=tuple(round(float(v),4) for v in p)
        if key not in seen and clear_segment(p,p,columns):seen.add(key);nodes.append(p)
    for height in heights:
        add(start[:2]+[height]);add(target[:2]+[height])
        for column in columns:
            if 'polytopes' in column:
                for polytope in column['polytopes']:
                    for point in polytope_section(polytope,height):add(point+[height])
            else:
                for a in (column['xy'][0][0]-.020,column['xy'][0][1]+.020):
                    for b in (column['xy'][1][0]-.020,column['xy'][1][1]+.020):add([a,b,height])
    return {'nodes':nodes,'edges':{},'blocked':[],'columns':columns}


def shortest_spatial_path(graph):
    nodes=graph['nodes'];cost=[1000.]*len(nodes);parent=[-1]*len(nodes);visited=[];cost[0]=0.
    for unused in nodes:
        remaining=[i for i in range(len(nodes)) if i not in visited]
        index=min(remaining,key=lambda i:cost[i])
        if cost[index]>=1000.:return None
        if index==1:
            path=[]
            while index!=0:path.append(index);index=parent[index]
            return list(reversed(path))
        visited.append(index)
        for j in remaining:
            if j==index:continue
            proposed=cost[index]+distance(nodes[index],nodes[j])
            if proposed>=cost[j]:continue
            key=(min(index,j),max(index,j))
            if key in graph['blocked']:continue
            if key not in graph['edges']:graph['edges'][key]=clear_segment(nodes[index],nodes[j],graph['columns'])
            if graph['edges'][key]:cost[j]=proposed;parent[j]=index
    return None


def spatial_ik_route(start,target,q,columns):
    graph=spatial_visibility_graph(start,target,columns)
    audit={'phase':control['phase'],'step':control['ticks'],'node_count':len(graph['nodes']),'attempts':[]}
    result.setdefault('spatial_route_search',[]).append(audit)
    while True:
        indices=shortest_spatial_path(graph)
        if indices is None:audit['status']='no_remaining_geometric_route';return None
        seed=get_robot_state().joint_positions['primary'];previous=0;valid=True
        row={'waypoints':[graph['nodes'][i] for i in indices]};audit['attempts'].append(row)
        for index in indices:
            a,b=graph['nodes'][previous],graph['nodes'][index]
            count=max(1,int(math.ceil(distance(a,b)/.035)))
            for step in range(1,count+1):
                point=[a[i]+(b[i]-a[i])*step/count for i in range(3)]
                solved=solve_ik(Pose(point,q,frame),seed_joints=seed)
                if not ik_acceptable(solved):
                    graph['blocked'].append((min(previous,index),max(previous,index)))
                    row.update(rejected_point=point,reason='continuous_ik_rejected',diagnostics=solved.diagnostics if solved.ok else solved.error.details)
                    valid=False;break
                seed=solved.joint_positions
            if not valid:break
            previous=index
        if valid:audit['status']='accepted';return row['waypoints']


def refresh_protected_views(protected):
    refreshed=[]
    audit={'step':control['ticks'],'objects':[]}
    result.setdefault('protected_multiview_refresh',[]).append(audit)
    for index,old in enumerate(protected):
        queries=('bottle of dish soap','dish soap bottle') if index==0 else ('white box',)
        row={'query':old['query'],'before':old['box'],'views':[]};audit['objects'].append(row)
        points=list(old['points'])
        for camera in ('agentview','robot0_eye_in_hand'):
            options=[]
            for query in queries:
                found=segment_text(camera,query)
                if not found.ok:continue
                for mask in found.segmentations:
                    if float(mask.score)<.02:continue
                    cloud=mask_to_point_cloud(mask,camera,target_frame=frame)
                    local=[p for p in cloud.points if all(old['box'][i][0]-.080<=float(p[i])<=old['box'][i][1]+.080 for i in range(3))]
                    if len(local)<40:continue
                    options.append((float(mask.score),local))
            if options:
                score,fresh=max(options,key=lambda pair:pair[0]);points.extend(fresh)
                row['views'].append({'camera':camera,'points':len(fresh),'score':score,'box':bounds(fresh)})
        voxels={tuple(int(round(float(v)/.002)) for v in p):[float(v) for v in p] for p in points}
        points=list(voxels.values());obj={**old,'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)],'query':old['query']+' (multi-view observed surface)','camera':'agentview+robot0_eye_in_hand','observed_step':min(old.get('observed_step',control['ticks']),control['ticks'])}
        row['after']=obj['box'];refreshed.append(obj);publish_cloud(obj,'protected_soap' if index==0 else 'protected_box')
    control['protected_refresh_step']=control['ticks']
    return refreshed


def refresh_transport_geometry():
    memory=control['held_tracking'];previous=memory['pose'];actual=get_robot_state().end_effector_poses['primary']
    delta=quaternion_product(actual.quaternion_wxyz,[previous['q'][0]]+[-float(v) for v in previous['q'][1:]])
    w,x,y,z=delta;matrix=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
    expected=[float(actual.position[i])+sum(matrix[i][j]*(memory['model']['center'][j]-previous['position'][j]) for j in range(3)) for i in range(3)]
    radius=max(memory['model']['box'][i][1]-memory['model']['box'][i][0] for i in range(3))+.040
    observed=observe_held(expected,radius)
    if observed is None:return None
    model=rigid_held_model(memory['model'],previous['position'],previous['q'],observed,actual)
    if control['ticks']-control.get('protected_refresh_step',-100)>=50:
        memory['protected']=refresh_protected_views(memory['protected'])
        update_link6_scene(memory['protected'],memory['door'])
    envelope=measured_transport_envelope(model,actual.quaternion_wxyz)
    columns=envelope_columns(memory['protected'],envelope)+observed_roof_columns(envelope)
    if memory['door'] is not None:
        panel=observed_panel_column(memory['door'],envelope)
        if panel is not None:columns.append(panel)
    control['held_tracking']={**memory,'model':model,'pose':{'position':list(actual.position),'q':list(actual.quaternion_wxyz)},'step':control['ticks']}
    control['planning_columns']=columns
    return columns


def polytope_depth(point,polytope):
    return min(min(sum(point[i]*s['axis'][i] for i in range(3))-s['low'],s['high']-sum(point[i]*s['axis'][i] for i in range(3))) for s in polytope['slabs'])


def clear_escape_segment(start,finish,columns,require_exit=False):
    count=max(1,int(math.ceil(distance(start,finish)/.003)))
    for column in columns:
        if 'polytopes' not in column:
            if segment_hits(start,finish,column):return False
            continue
        for polytope in column['polytopes']:
            previous=polytope_depth(start,polytope)
            if previous<0:
                if polytope_segment_hits(start,finish,polytope):return False
                continue
            for k in range(1,count+1):
                point=[start[i]+k*(finish[i]-start[i])/count for i in range(3)]
                depth=polytope_depth(point,polytope)
                if max(0.,depth)>max(0.,previous)+.00001:return False
                previous=depth
            if require_exit and previous>=0:return False
    return True


def retreat_from_updated_geometry(columns,q):
    start=list(get_robot_state().end_effector_poses['primary'].position);candidates=[]
    for column in columns:
        for polytope in column.get('polytopes',[]):
            if polytope_depth(start,polytope)<0:continue
            for slab in polytope['slabs']:
                axis=slab['axis'];projection=sum(start[i]*axis[i] for i in range(3))
                for direction,depth in (([-v for v in axis],projection-slab['low']),(axis,slab['high']-projection)):
                    for margin in (.020,.040):
                        if depth+margin>.15:continue
                        target=[start[i]+(depth+margin)*direction[i] for i in range(3)]
                        if clear_escape_segment(start,target,columns,True):candidates.append((depth+margin,target))
    candidates.sort(key=lambda row:row[0]);audit={'step':control['ticks'],'candidates':len(candidates)}
    result.setdefault('updated_geometry_retreats',[]).append(audit)
    for length,target in candidates:
        solved=solve_ik(Pose(target,q,frame),seed_joints=get_robot_state().joint_positions['primary'])
        if not ik_acceptable(solved):continue
        audit.update(target=target,distance_m=length,basis='exit newly estimated padding with monotonically decreasing penetration and no entry into another exclusion')
        audit['executed']=move(target,q,'held_geometry_retreat',columns,.006)
        return audit['executed']
    audit['reason']='no_reachable_monotone_exit';return False


def transit(target, q, columns, phase):
    start = list(get_robot_state().end_effector_poses['primary'].position)
    control['planning_columns']=columns
    control['phase']=phase
    control['active_target']=list(target)
    control['planned_route']=[]
    control['candidate_targets']=[{'point':list(target),'status':'candidate'}]
    control['route_status']='SEARCHING ROUTES'
    control['plan_version']+=1
    plans = [[target]]
    heights = [max(start[2], target[2])+.008]
    heights += sorted(set(c['ceiling']+.020 for c in columns if c['ceiling']+.020 > heights[0]))
    for height in heights:
        high_start = start[:2]+[height]
        high_target = target[:2]+[height]
        if not clear_segment(start, high_start, columns) or not clear_segment(high_target, target, columns):
            continue
        route = planar_route(high_start, high_target, columns, height)
        if route is not None:
            plans.append([high_start]+route+[target])
    feasible = []
    for route in plans:
        previous = start
        seed = get_robot_state().joint_positions['primary']
        valid, cost = True, 0.
        for goal in route:
            if not clear_segment(previous, goal, columns):
                valid = False
                break
            cost += distance(previous, goal)
            count = max(1, int(math.ceil(distance(previous, goal)/.035)))
            for k in range(1, count+1):
                point = [previous[i]+(goal[i]-previous[i])*k/count for i in range(3)]
                solved = solve_ik(Pose(point, q, frame), seed_joints=seed)
                if not ik_acceptable(solved):
                    valid = False
                    break
                seed = solved.joint_positions
            if not valid:
                break
            previous = goal
        if valid:
            feasible.append((cost, route))
    if not feasible:
        route=spatial_ik_route(start,target,q,columns)
        if route is not None:feasible.append((sum(distance(a,b) for a,b in zip([start]+route,route)),route))
    if not feasible:
        control['route_status']='NO FEASIBLE ROUTE'
        result.setdefault('plans',[]).append({'phase':phase,'step':control['ticks'],'status':'no_route','target':target,'columns':columns})
        result['motions'].append({'phase': phase, 'reason': 'no_feasible_observed_route', 'target': target, 'control_step': control['ticks']})
        return False
    feasible.sort(key=lambda item: item[0])
    selected=[start]+[list(p) for p in feasible[0][1]]
    control['planned_route']=selected
    control['route_status']='ACCEPTED ROUTE'
    control['candidate_targets']=[]
    result.setdefault('plans',[]).append({'phase':phase,'step':control['ticks'],'status':'accepted','waypoints':selected,'columns':columns})
    control['transit_active']=True
    try:
        for goal in feasible[0][1]:
            while True:
                if move(goal,q,phase,columns,.010):break
                if phase in ('carry_to_front','insert_cup') and result['motions'][-1].get('reason') in ('refresh_carried_RGBD','protected_region_precheck','motion_stagnated_replan'):
                    columns=refresh_transport_geometry()
                    if columns is None:
                        control['route_status']='HELD LOCALIZATION UNAVAILABLE';return False
                    current=list(get_robot_state().end_effector_poses['primary'].position)
                    if not clear_segment(current,current,columns):
                        if not retreat_from_updated_geometry(columns,q):return False
                        columns=refresh_transport_geometry()
                        if columns is None:return False
                        return transit(target,q,columns,phase)
                    if clear_segment(current,goal,columns) and result['motions'][-1].get('reason')=='refresh_carried_RGBD':continue
                    result.setdefault('transport_replans',[]).append({'step':control['ticks'],'reason':'updated held RGB-D invalidates next segment','goal':goal})
                    return transit(target,q,columns,phase)
                control['route_status']='EXECUTION BLOCKED'
                return False
    finally:
        control['transit_active']=False
    control['route_status']='ROUTE REACHED'
    return True



def hand_rotation_columns(protected,start_q,goal_q):
    points=[];q=list(start_q)
    for index in range(45):
        points.extend(robot_hand_offsets(q))
        if abs(sum(float(q[i])*float(goal_q[i]) for i in range(4)))>.99999:break
        q=quaternion_step(q,goal_q)
    points.extend(robot_hand_offsets(goal_q))
    envelope=[[min(point[i] for point in points)-.005,max(point[i] for point in points)+.005] for i in range(3)]
    return envelope_columns(protected,envelope,[points])




def grasp_candidates(cup, audit):
    body_choices=[]
    generated = generate_grasps(cup['camera'], cup['mask'], max_candidates=40)
    if not generated.ok:
        audit['grasp_error'] = 'provider_no_grasps'
        return body_choices
    choices = list(body_choices)
    audit['grasps'] = []
    for grasp in generated.grasps:
        matrix = grasp.pose.as_matrix()
        axis = [float(matrix[i, 2]) for i in range(3)]
        # Shared robot calibration: CGN hand-base -> public Panda EEF, 100mm.
        position = [float(grasp.pose.position[i])+.100*axis[i] for i in range(3)]
        pre = [position[i]-.075*axis[i] for i in range(3)]
        q = list(grasp.pose.quaternion_wxyz)
        row = {'provider': 'contact_graspnet', 'width_m': float(grasp.width_m), 'target': position, 'approach': axis}
        audit['grasps'].append(row)
        if not .004 < float(grasp.width_m) <= .080:
            row['rejected'] = 'robot_aperture'
            continue
        seed = get_robot_state().joint_positions['primary']
        before = entry_ik(pre,q,seed)
        contact = entry_ik(position,q,before.joint_positions if before.ok else seed)
        row['ik_pre'], row['ik_contact'] = before.diagnostics if before.ok else before.error.details, contact.diagnostics if contact.ok else contact.error.details
        if not ik_acceptable(before) or not ik_acceptable(contact):
            row['rejected'] = 'ik_residual'
            continue
        row['accepted'] = True
        choices.append({'position': position, 'pre': pre, 'q': q, 'axis': axis, 'provider': 'contact_graspnet'})
    return choices


def approach_quaternion(normal, downward):
    # Orthonormal hand axes built from an observed horizontal panel normal.
    z = [normal[0]*math.cos(downward), normal[1]*math.cos(downward), -math.sin(downward)]
    x = [-normal[1], normal[0], 0.]
    y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]]
    m = [[x[i], y[i], z[i]] for i in range(3)]
    trace = m[0][0]+m[1][1]+m[2][2]
    if trace > 0:
        scale = 2*math.sqrt(1+trace)
        return [.25*scale, (m[2][1]-m[1][2])/scale, (m[0][2]-m[2][0])/scale, (m[1][0]-m[0][1])/scale]
    k = max(range(3), key=lambda i: m[i][i])
    i, j = (k+1)%3, (k+2)%3
    scale = 2*math.sqrt(max(.0000001, 1+m[k][k]-m[i][i]-m[j][j]))
    q = [(m[j][i]-m[i][j])/scale, 0., 0., 0.]
    q[k+1], q[i+1], q[j+1] = .25*scale, (m[i][k]+m[k][i])/scale, (m[j][k]+m[k][j])/scale
    return q


def close_observed_door(appliance, protected):
    columns = strict_columns(protected, .09, .10)
    result['door_attempts'] = []
    while not control['stopped'] and control['ticks'] < TOTAL_ACTION_BUDGET:
        door = observe_region(('microwave door', 'open microwave door'), 'door')
        if door is None:
            return 'door_not_observed'
        points = door['points']
        cx, cy = door['center'][:2]
        xx = sum((float(p[0])-cx)**2 for p in points)
        yy = sum((float(p[1])-cy)**2 for p in points)
        xy = sum((float(p[0])-cx)*(float(p[1])-cy) for p in points)
        angle = .5*math.atan2(2*xy, xx-yy)
        tangent = [math.cos(angle), math.sin(angle)]
        normal = [-tangent[1], tangent[0]]
        toward = [appliance['center'][i]-door['center'][i] for i in range(2)]
        if sum(normal[i]*toward[i] for i in range(2)) < 0:
            normal = [-v for v in normal]
        point = [cx, cy, quantile([p[2] for p in points], .75)]
        chosen = None
        for tilt in (25., 40., 10.):
            q = approach_quaternion(normal, tilt*math.pi/180.)
            axis = [normal[0]*math.cos(tilt*math.pi/180.), normal[1]*math.cos(tilt*math.pi/180.), -math.sin(tilt*math.pi/180.)]
            contact = [point[i]-.015*axis[i] for i in range(3)]
            pre = [contact[i]-.075*axis[i] for i in range(3)]
            solved = solve_ik(Pose(pre, q, frame), seed_joints=get_robot_state().joint_positions['primary'])
            final = solve_ik(Pose(contact, q, frame), seed_joints=solved.joint_positions if solved.ok else get_robot_state().joint_positions['primary'])
            if ik_acceptable(solved) and ik_acceptable(final):
                chosen = {'pre': pre, 'contact': contact, 'q': q, 'tilt': tilt}
                break
        audit = {'door': summary(door), 'observed_normal': normal, 'contact_point': point, 'candidate': chosen}
        result['door_attempts'].append(audit)
        if chosen is None:
            return 'door_approach_ik_unavailable'
        if not grip(False):return 'door_gripper_interrupted'
        current=get_robot_state().end_effector_poses['primary']
        columns=hand_rotation_columns(protected,current.quaternion_wxyz,chosen['q'])
        if not move(list(current.position),chosen['q'],'door_orient_in_place',columns,.015):return 'door_orientation_failed'
        columns=empty_hand_columns(protected,get_robot_state().end_effector_poses['primary'].quaternion_wxyz)
        if not transit(chosen['pre'], chosen['q'], columns, 'door_precontact'):
            return 'door_precontact_failed'
        if not move(chosen['contact'], chosen['q'], 'door_contact', columns):
            return 'door_contact_failed'
        push = [chosen['contact'][i]+(.04*normal[i] if i < 2 else 0.) for i in range(3)]
        audit['push_ok'] = move(push, chosen['q'], 'door_push', columns)
        if control['stopped']:
            return 'native_terminated'
        pose = get_robot_state().end_effector_poses['primary']
        retreat = [float(pose.position[i])-(.055*normal[i] if i < 2 else -.025) for i in range(3)]
        if not move(retreat, chosen['q'], 'door_retreat', columns):
            return 'door_retreat_failed'
    return 'episode_ended_or_budget'


def quaternion_product(a,b):
    w,x,y,z=[float(v) for v in a];u,v,t,s=[float(v) for v in b]
    return [w*u-x*v-y*t-z*s,w*v+x*u+y*s-z*t,w*t-x*s+y*u+z*v,w*s+x*t-y*v+z*u]


def align_camera_forward(q,forward,desired):
    a=[float(v) for v in forward];b=[float(v) for v in desired]
    na=math.sqrt(sum(v*v for v in a));nb=math.sqrt(sum(v*v for v in b))
    a=[v/na for v in a];b=[v/nb for v in b]
    dot=max(-1.,min(1.,sum(a[i]*b[i] for i in range(3))))
    cross=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    if dot<-.999:return None
    delta=[1.+dot]+cross;norm=math.sqrt(sum(v*v for v in delta));delta=[v/norm for v in delta]
    return quaternion_product(delta,q)


def inspect_cavity_floor(appliance,interior,cup,protected):
    audit={'stage':'active_wrist_depth_floor','initial_support_points':len(interior['points'])}
    result['active_perception']=audit
    home=get_robot_state().end_effector_poses['primary']
    outward=observed_entry_outward(appliance,cup)
    # Position and gaze are derived from the accepted observed cavity and the
    # public wrist camera calibration, never a native fixture transform.
    target=[.5*sum(interior['box'][i]) for i in range(3)]
    target[2]=quantile([p[2] for p in interior['points']],.05)+.040
    view=[target[i]+.22*outward[i] for i in range(2)]+[appliance['box'][2][1]+.080]
    q=list(home.quaternion_wxyz)
    columns=empty_hand_columns(protected,q)
    if not transit(view,q,columns,'inspect_cavity_position'):
        audit['reason']='inspection_position_unreached';return interior
    for attempt in range(3):
        observation=get_observation();camera=observation.cameras['robot0_eye_in_hand'];matrix=camera.camera_pose.as_matrix()
        pose=get_robot_state().end_effector_poses['primary']
        direction=[target[i]-float(matrix[i,3]) for i in range(3)]
        forward=[float(matrix[i,2]) for i in range(3)]
        norm=math.sqrt(sum(v*v for v in direction))
        alignment=sum(forward[i]*direction[i] for i in range(3))/norm
        if alignment>.995:break
        newq=align_camera_forward(pose.quaternion_wxyz,forward,direction)
        if newq is None:break
        points=robot_hand_offsets(pose.quaternion_wxyz)+robot_hand_offsets(newq)
        envelope=[[min(p[i] for p in points)-.010,max(p[i] for p in points)+.010] for i in range(3)]
        columns=envelope_columns(protected,envelope,[points])
        if not move(list(pose.position),newq,'inspect_cavity_gaze',columns,.015):break
    observation=get_observation();camera=observation.cameras['robot0_eye_in_hand'];matrix=camera.camera_pose.as_matrix();k=camera.intrinsics
    # The active depth observation is already a floor-only cloud. Its
    # lower tail contains lip/depth-edge pixels, not a representative plane.
    floor=quantile([p[2] for p in interior['points']],.50 if 'floor' in interior['query'] else .05)
    front=quantile([sum(float(p[i])*outward[i] for i in range(2)) for p in appliance['points']],.98)
    points=[]
    height,width=camera.depth_m.shape
    for v in range(0,height,3):
        for u in range(0,width,3):
            d=float(camera.depth_m[v,u])
            if not .03<d<2.:continue
            local=[(u-float(k[0,2]))*d/float(k[0,0]),(v-float(k[1,2]))*d/float(k[1,1]),d]
            point=[sum(float(matrix[i,j])*local[j] for j in range(3))+float(matrix[i,3]) for i in range(3)]
            if abs(point[2]-floor)>.010:continue
            if not all(appliance['box'][i][0]-.015<point[i]<appliance['box'][i][1]+.015 for i in range(2)):continue
            if sum(point[i]*outward[i] for i in range(2))>front-.005:continue
            points.append(point)
    audit.update(measured_floor_points=len(points),observed_step=control['ticks'],view=view,estimated_floor_z=floor,
                 basis='actual wrist depth pixels filtered by observed appliance bounds and observed support plane')
    accepted=interior
    if len(points)>=40:
        accepted={'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)],
                  'query':'microwave floor (wrist depth estimate)','camera':'robot0_eye_in_hand','score':interior['score'],'observed_step':control['ticks']}
        publish_cloud(accepted,'interior');audit['accepted']=True;audit['support_bounds']=accepted['box']
    else:audit['accepted']=False
    pose=get_robot_state().end_effector_poses['primary']
    columns=empty_hand_columns(protected,pose.quaternion_wxyz)
    transit(list(home.position),list(pose.quaternion_wxyz),columns,'inspection_return_position')
    pose=get_robot_state().end_effector_poses['primary']
    points=robot_hand_offsets(pose.quaternion_wxyz)+robot_hand_offsets(home.quaternion_wxyz)
    envelope=[[min(p[i] for p in points)-.010,max(p[i] for p in points)+.010] for i in range(3)]
    move(list(home.position),list(home.quaternion_wxyz),'inspection_restore_orientation',envelope_columns(protected,envelope,[points]),.015)
    return accepted


def external_floor_support(appliance,interior,cup,protected):
    low,high=interior['box'][2]
    choices=[]
    for fraction in (.02,.05,.10,.15,.20,.25,.30):
        z=quantile([p[2] for p in interior['points']],fraction)
        if z>low+.45*(high-low):continue
        points=[p for p in interior['points'] if abs(float(p[2])-z)<.006 and all(appliance['box'][i][0]-.010<=float(p[i])<=appliance['box'][i][1]+.010 for i in range(2))]
        if len(points)<80:continue
        box=bounds(points);area=(box[0][1]-box[0][0])*(box[1][1]-box[1][0])
        choices.append((area*math.sqrt(len(points)),points))
    if not choices:return interior
    points=max(choices,key=lambda item:item[0])[1]
    floor={**interior,'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)],'query':'microwave floor (external depth estimate)'}
    publish_cloud(floor,'interior');result['floor_observation']={'source':'external RGB-D horizontal support','points':len(points),'bounds':floor['box']}
    return floor


def refresh_floor_depth(appliance,interior,cup):
    z=quantile([p[2] for p in interior['points']],.5 if 'floor' in interior['query'] else .05)
    outward=observed_entry_outward(appliance,cup)
    front=quantile([sum(float(p[i])*outward[i] for i in range(2)) for p in appliance['points']],.98)
    observation=get_observation();accepted=[];views=[]
    for name in ('agentview','robot0_eye_in_hand'):
        camera=observation.cameras[name];matrix=camera.camera_pose.as_matrix();k=camera.intrinsics;points=[]
        height,width=camera.depth_m.shape
        for v in range(0,height,2):
            for u in range(0,width,2):
                d=float(camera.depth_m[v,u])
                if not .03<d<2.:continue
                local=[(u-float(k[0,2]))*d/float(k[0,0]),(v-float(k[1,2]))*d/float(k[1,1]),d]
                p=[sum(float(matrix[i,j])*local[j] for j in range(3))+float(matrix[i,3]) for i in range(3)]
                if abs(p[2]-z)>.006:continue
                if not all(appliance['box'][i][0]+.005<p[i]<appliance['box'][i][1]-.005 for i in range(2)):continue
                if sum(p[i]*outward[i] for i in range(2))>front-.005:continue
                points.append(p)
        views.append({'camera':name,'accepted_points':len(points)});accepted+=points
    result['floor_depth_refresh']={'source':'actual external and wrist depth; accepted observed housing bounds and observed floor plane','views':views,'step':control['ticks']}
    if len(accepted)<40:return interior
    points=interior['points']+accepted
    floor={**interior,'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)],'query':'microwave floor (multi-view RGB-D)','camera':'agentview+robot0_eye_in_hand','observed_step':control['ticks']}
    publish_cloud(floor,'interior');result['floor_depth_refresh']['bounds']=floor['box'];return floor


def run_stage():
    memory=stage_memory
    control['gripper']=0.
    cup=memory['cup'];lifted=memory['lifted'];interior=memory['interior'];door=memory['door'];protected=memory['protected']
    appliance=memory['appliance'];reference=memory['appliance_reference']
    control['observed_table_support']=cup['box'][2][0]
    # Static housing support was visually observed before the door moved.
    # Remove the separately articulated panel from the merged new mask using
    # that accepted RGB-D support, not an asset size or hidden pose.
    points=[p for p in appliance['points'] if all(reference['box'][i][0]-.015<=float(p[i])<=reference['box'][i][1]+.015 for i in range(3))]
    if len(points)<40:return 'static_housing_observation_unresolved'
    appliance={**appliance,'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)]}
    for obj,role in [(appliance,'appliance'),(interior,'interior'),(lifted,'cup'),(door,'door')]+[(o,'protected_soap' if i==0 else 'protected_box') for i,o in enumerate(protected)]:
        obj['observed_step']=obj.get('observed_step',memory['prefix_steps'])-memory['prefix_steps']
        publish_cloud(obj,role)
    control['observed_appliance']=appliance
    result['scene']={'cup':cup,'appliance':summary(appliance),'interior':summary(interior),'protected':[summary(o) for o in protected]}
    result['experiment_stage']='resume_front_approach'
    result['checkpoint_prefix_steps']=memory['prefix_steps']
    result['preopen_verified']=True;result['opening_verification']=memory['opening_verification']
    result['static_housing_filter']={'source':'earlier accepted RGB-D housing cloud','reference':summary(reference),'merged_points':len(memory['appliance']['points']),'retained_points':len(points)}
    grasp=dict(memory['grasp']);grasp['q']=list(get_robot_state().end_effector_poses['primary'].quaternion_wxyz)
    audit={'stage':'entry_from_verified_held_checkpoint','grasp':grasp,'lift_verified_in_prefix':True}
    result['attempts'].append(audit)
    result['scene']['interior']=summary(interior)
    protected=refresh_protected_views(protected)
    update_link6_scene(protected,door)
    current=get_robot_state().end_effector_poses['primary']
    control['held_tracking']={'model':lifted,'pose':{'position':list(current.position),'q':list(current.quaternion_wxyz)},'protected':protected,'door':door,'step':control['ticks']}
    control['phase']='resume_front_approach'
    columns=refresh_transport_geometry()
    if columns is None:return 'front_resume_localization_unavailable'
    lifted=control['held_tracking']['model'];protected=control['held_tracking']['protected']
    placement=choose_observed_placement(cup,lifted,interior,columns,grasp['q'],audit)
    entry={'q':grasp['q'],'placement':placement,'columns':columns} if placement is not None else None
    if entry is None:return 'no_observed_front_entry'
    placement=entry['placement']
    held_columns=entry['columns']
    grasp['q']=entry['q']
    audit['placement']=placement
    front,insertion,release=placement['front'],placement['insert'],placement['release']
    while control['ticks']<TOTAL_ACTION_BUDGET and not control['stopped']:
        if transit(front,grasp['q'],held_columns,'carry_to_front'):break
        if control['stopped']:return 'front_transport_interrupted'
        control.setdefault('rejected_front_targets',[]).append(list(front))
        held_columns=refresh_transport_geometry()
        if held_columns is None:return 'front_replan_localization_unavailable'
        protected=control['held_tracking']['protected']
        placement=choose_observed_placement(cup,control['held_tracking']['model'],interior,held_columns,grasp['q'],audit)
        if placement is None:return 'front_replan_no_alternative'
        front,insertion,release=placement['front'],placement['insert'],placement['release']
        result.setdefault('entry_approach_replans',[]).append({'step':control['ticks'],'placement':placement})
    else:return 'front_transport_budget'
    held_columns=refresh_transport_geometry()
    if held_columns is None:return 'arrival_held_geometry_unavailable'
    protected=control['held_tracking']['protected']
    placement=choose_observed_placement(cup,control['held_tracking']['model'],interior,held_columns,grasp['q'],audit)
    if placement is None:return 'arrival_entry_geometry_unavailable'
    audit['arrival_placement']=placement
    front,insertion,release=placement['front'],placement['insert'],placement['release']
    if not transit(front,grasp['q'],held_columns,'carry_to_front'):return 'arrival_front_adjustment_failed'
    if not transit(insertion, grasp['q'], held_columns, 'insert_cup'):
        return 'insertion_failed'
    audit['visual_insertion_corrections']=[]
    for correction in range(6):
        visible=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
        if visible is None:return 'inserted_cup_not_observed'
        current=get_robot_state().end_effector_poses['primary']
        delta=[placement['floor_center'][i]-visible['center'][i] for i in range(2)]
        error=math.sqrt(sum(v*v for v in delta))
        audit['visual_insertion_corrections'].append({'iteration':correction,'observed':summary(visible),'error_xy_m':error})
        if error<=.018:break
        envelope=measured_transport_envelope(visible,grasp['q']);held_columns=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
        fresh_door=observe_region(('open microwave door','microwave door'),'carry_door_geometry')
        if fresh_door is not None:
            panel=observed_panel_column(fresh_door,envelope)
            if panel is not None:held_columns.append(panel)
        target=[float(current.position[i])+delta[i] for i in range(2)]+[float(current.position[2])]
        if not move(target,grasp['q'],'visual_insert_correction',held_columns,.010):return 'visual_insertion_correction_failed'
    else:return 'visual_insertion_not_aligned'
    # Re-anchor lowering to the observed held cup after any contact/slip.
    current=get_robot_state().end_effector_poses['primary']
    release=list(current.position[:2])+[placement['floor_observed']+float(current.position[2])-visible['box'][2][0]+.006]
    lowered=move(release,grasp['q'],'lower_cup',held_columns,.008)
    if not lowered:
        if control['stopped']:return 'release_interrupted'
        attained=get_robot_state().end_effector_poses['primary']
        visible=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
        error=distance(attained.position,release)
        alignment=abs(sum(float(attained.quaternion_wxyz[i])*float(grasp['q'][i]) for i in range(4)))
        gap=(visible['box'][2][0]-placement['floor_observed']) if visible is not None else None
        expected=[placement['floor_center'][i] for i in range(2)]
        xy_error=distance(visible['center'][:2],expected) if visible is not None else 100.
        acceptable=visible is not None and -.010<=gap<=.025 and error<=.020 and alignment>=.998 and xy_error<=.020
        audit['visual_support_release']={'TCP_error_m':error,'observed_bottom_floor_gap_m':gap,'observed_center_error_xy_m':xy_error,'accepted':acceptable,'basis':'fresh RGB-D plus observed floor and measured robot pose; no contact truth'}
        if not acceptable:return 'release_support_not_verified'
    if not grip(True):return 'release_interrupted'
    audit['released'] = True
    if control['stopped']:
        return 'native_terminated'
    columns=empty_hand_columns(protected,grasp['q'])
    if not transit(front, grasp['q'], columns, 'empty_retreat'):
        return 'empty_retreat_failed'
    current=get_robot_state().end_effector_poses['primary']
    observe_pose=[float(robot.end_effector_poses['primary'].position[0]),cup['center'][1],max(float(robot.end_effector_poses['primary'].position[2]),appliance['box'][2][1]+.080)]
    transit(observe_pose,list(current.quaternion_wxyz),columns,'clear_external_door_view')
    return close_observed_door(appliance, protected)


def robot_hand_offsets(q):
    w,x,y,z=[float(v) for v in q]
    rotation=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
              [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
              [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
    opening=max(0.,min(1.,float(get_robot_state().gripper_positions['primary'])))*.040
    local=[]
    # Public quaternion is robot eef-link orientation, not gripper-root
    # orientation. Own root -90deg and hand geom +90deg cancel.
    for p in ROBOT_HAND_VERTICES:local.append([p[0],p[1],p[2]-.097])
    for p in ROBOT_FINGER_VERTICES:
        local.append([p[0],p[1]+opening,p[2]+.0524-.097])
        local.append([-p[0],-p[1]-opening,p[2]+.0524-.097])
    for sign in (-1.,1.):
        for a in (-.008,.008):
            for b in (-.004,.004):
                for c in (-.008,.008):local.append([a,sign*(opening+.0035)+b,-.0036+c])
    return [[sum(rotation[i][j]*p[j] for j in range(3)) for i in range(3)] for p in local]


def measured_transport_envelope(cup,q):
    pose=get_robot_state().end_effector_poses['primary']
    offsets=[[float(p[i])-float(pose.position[i]) for i in range(3)] for p in cup['points']]
    hand=robot_hand_offsets(q)
    control['transport_support_components']=[list(offsets),hand]
    offsets+=hand
    control['transport_support_points']=offsets
    return [[min(p[i] for p in offsets)-.005,max(p[i] for p in offsets)+.005] for i in range(3)]


def empty_hand_columns(protected,q):
    points=robot_hand_offsets(q)
    envelope=[[min(p[i] for p in points)-.005,max(p[i] for p in points)+.005] for i in range(3)]
    return envelope_columns(protected,envelope,[points])


def yaw_quaternion(q,angle):
    a,b=math.cos(angle/2),math.sin(angle/2)
    w,x,y,z=[float(v) for v in q]
    return [a*w-b*z,a*x-b*y,a*y+b*x,a*z+b*w]


def yaw_points(points,origin,angle):
    c,s=math.cos(angle),math.sin(angle)
    return [[origin[0]+c*(float(p[0])-origin[0])-s*(float(p[1])-origin[1]),
             origin[1]+s*(float(p[0])-origin[0])+c*(float(p[1])-origin[1]),float(p[2])] for p in points]


def observed_entry_outward(appliance,cup):
    # Principal normal of the observed appliance facade, signed toward the
    # initial cup. This is a visual estimate, not a native hinge/asset axis.
    pts=appliance['points'];center=appliance['center']
    xx=sum((float(p[0])-center[0])**2 for p in pts)
    yy=sum((float(p[1])-center[1])**2 for p in pts)
    xy=sum((float(p[0])-center[0])*(float(p[1])-center[1]) for p in pts)
    angle=.5*math.atan2(2*xy,xx-yy)
    normal=[-math.sin(angle),math.cos(angle)]
    if sum(normal[i]*(cup['center'][i]-center[i]) for i in range(2))<0:normal=[-v for v in normal]
    return normal


def entry_ik(target,q,seed):
    seeds=[list(seed),stage_memory['home_joints']]
    seeds.append([.5*(float(a)+float(b)) for a,b in zip(seeds[0],seeds[1])])
    last=None
    for values in seeds:
        last=solve_ik(Pose(target,q,frame),seed_joints=values)
        if ik_acceptable(last):return last
    return last


def choose_observed_placement(cup,lifted,interior,columns,q,audit):
    control['phase']='choose_observed_entry'
    control['planning_columns']=columns
    control['planned_route']=[];control['active_target']=None
    control['route_status']='SEARCHING FRONT-ENTRY POSES';control['candidate_targets']=[]
    # The active depth observation is already a floor-only cloud. Its
    # lower tail contains lip/depth-edge pixels, not a representative plane.
    floor=quantile([p[2] for p in interior['points']],.50 if 'floor' in interior['query'] else .05)
    floor_points=[p for p in interior['points'] if abs(float(p[2])-floor)<=.006]
    if len(floor_points)<30:return None
    appliance=control['observed_appliance']
    outward=observed_entry_outward(appliance,cup)
    front_plane=quantile([sum(float(p[i])*outward[i] for i in range(2)) for p in appliance['points']],.98)
    support=control['transport_support_points']
    inward_support=min(sum(p[i]*outward[i] for i in range(2)) for p in support)
    pose=get_robot_state().end_effector_poses['primary']
    feasible=[];candidates=[]
    if interior.get('_placement_centers') is None:
        centers=[]
        for fx in (.5,.25,.75,.15,.85,.95,.98):
            for fy in (.5,.25,.75,.90,.98):
                desired=[quantile([p[0] for p in floor_points],fx),quantile([p[1] for p in floor_points],fy)]
                point=min(floor_points,key=lambda p:distance([float(p[0]),float(p[1])],desired))
                centers.append([float(point[0]),float(point[1])])
        interior['_placement_centers']=centers
    cup_front=max(sum((float(point[i])-lifted['center'][i])*outward[i] for i in range(2)) for point in lifted['points'])
    for center in interior['_placement_centers']:
        release=[center[i]+float(pose.position[i])-lifted['center'][i] for i in range(2)]+[floor+float(pose.position[2])-lifted['box'][2][0]+.006]
        insert=release[:2]+[release[2]+.018]
        if sum(center[i]*outward[i] for i in range(2))+cup_front>front_plane-.010:
            candidates.append({'floor_center':center,'reason':'observed_cup_not_fully_behind_opening_plane'})
            continue
        amount=max(.025,front_plane+.025-(sum(insert[i]*outward[i] for i in range(2))+inward_support))
        if not clear_segment(release,release,columns):
            candidates.append({'floor_center':center,'reason':'release_geometry_blocked'});continue
        tangent=[-outward[1],outward[0]]
        projected=[sum(float(p[i])*tangent[i] for i in range(2)) for p in floor_points]
        width=quantile(projected,.98)-quantile(projected,.02)
        for fraction in (0.,.20,-.20,.40,-.40,.60,-.60):
            offset=fraction*width
            front=[insert[i]+amount*outward[i]+offset*tangent[i] for i in range(2)]+[insert[2]]
            row={'floor_center':center,'release':release,'insert':insert,'front':front,'outward':outward,'front_plane_from_RGBD':front_plane,'lateral_offset_m':offset}
            candidates.append(row);control['candidate_targets'].append({'point':front,'status':'candidate'})
            if any(distance(front,previous)<.012 for previous in control.get('rejected_front_targets',[])):
                row['reason']='previously_blocked_front_target';continue
            if not clear_segment(release,release,columns) or not clear_segment(front,insert,columns):
                row['reason']='front_entry_swept_geometry_blocked';row['blocked_by']=[c.get('role','protected') for c in columns if segment_hits(release,release,c) or segment_hits(front,insert,c)];continue
            seed=get_robot_state().joint_positions['primary']
            valid=True
            for target in (front,insert,release):
                ik=entry_ik(target,q,seed)
                if not ik_acceptable(ik):
                    row['ik_rejected_target']=target;row['ik_diagnostics']=ik.diagnostics if ik.ok else ik.error.details;valid=False;break
                seed=ik.joint_positions
            if not valid:row['reason']='front_entry_ik';continue
            row['reason']='candidate_reachable'
            cost=distance(list(pose.position),front)+distance(front,insert)
            feasible.append((cost,{'floor_observed':floor,'floor_patch_points':len(floor_points),'front':front,'insert':insert,'release':release,'floor_center':center,'entry_outward':outward}))
            break
    audit['placement_search']=candidates
    if not feasible:control['route_status']='NO FRONT-ENTRY POSE';return None
    feasible.sort(key=lambda item:item[0]);chosen=feasible[0][1]
    control['active_target']=chosen['front'];control['route_status']='FRONT ENTRY SELECTED'
    return chosen


def axis_quaternion(q,axis,angle):
    a=math.cos(angle/2);b=[math.sin(angle/2)*v for v in axis]
    w,x,y,z=[float(v) for v in q];u,v,t=b
    return [a*w-u*x-v*y-t*z,a*x+u*w+v*z-t*y,a*y-u*z+v*w+t*x,a*z+u*y-v*x+t*w]


def axis_points(points,origin,axis,angle):
    c,s=math.cos(angle),math.sin(angle);a,b,d=axis;out=[]
    for point in points:
        x,y,z=[float(point[i])-origin[i] for i in range(3)]
        dot=a*x+b*y+d*z
        out.append([origin[0]+c*x+s*(b*z-d*y)+(1-c)*dot*a,
                    origin[1]+c*y+s*(d*x-a*z)+(1-c)*dot*b,
                    origin[2]+c*z+s*(a*y-b*x)+(1-c)*dot*d])
    return out


def held_orientation(q,points,origin,axis,tilt,yaw):
    tilted=axis_points(points,origin,axis,tilt)
    return yaw_quaternion(axis_quaternion(q,axis,tilt),yaw),yaw_points(tilted,origin,yaw)


def observed_roof_columns(envelope):
    appliance=control['observed_appliance']
    z=quantile([p[2] for p in appliance['points']],.98)
    top=[p for p in appliance['points'] if abs(float(p[2])-z)<.012]
    if len(top)<40:return []
    box=bounds(top)
    # Thin surface occupancy and uncertainty from measured roof points, not
    # a solid appliance box, asset thickness, or hidden cavity geometry.
    box[2]=[min(box[2][0],z-.006),max(box[2][1],z+.006)]
    columns=envelope_columns([{'box':box}],envelope)
    for column in columns:
        column['role']='observed_roof_routing_only'
        column['source']='observed appliance top-plane RGB-D support with 6mm depth uncertainty'
        column['observed_surface_box']=box
    return columns


def observe_held(expected,radius):
    audit={'stage':'held_multiview_localization','expected_from_robot_motion':expected,'radius_m':radius,'observed_step':control['ticks'],'candidates':[]}
    result.setdefault('held_observations',[]).append(audit)
    for camera in ('agentview','robot0_eye_in_hand'):
        accepted=[]
        for query in ('mug','yellow mug','white yellow mug'):
            found=segment_text(camera,query)
            if not found.ok:continue
            for mask in found.segmentations:
                if float(mask.score)<.02:continue
                cloud=mask_to_point_cloud(mask,camera,target_frame=frame)
                local=[p for p in cloud.points if distance(p,expected)<=radius]
                row={'camera':camera,'query':query,'score':float(mask.score),'raw_points':len(cloud.points),'local_points':len(local)}
                audit['candidates'].append(row)
                if len(local)<40:continue
                obj={'points':local,'box':bounds(local),'center':[quantile([p[i] for p in local],.5) for i in range(3)],'camera':camera,'query':query,'score':float(mask.score),'observed_step':control['ticks']}
                accepted.append(obj)
        if accepted:
            chosen=min(accepted,key=lambda a:distance(a['center'],expected)-.01*a['score'])
            audit['accepted']=summary(chosen);publish_cloud(chosen,'cup');return chosen
    audit['reason']='held_object_not_observed_near_motion_prediction'
    return None


def rigid_held_model(predicted,origin,intended_q,observed,actual):
    inverse=[intended_q[0]]+[-float(v) for v in intended_q[1:]]
    delta=quaternion_product(actual.quaternion_wxyz,inverse)
    w,x,y,z=delta
    matrix=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
    def transform(p):return [float(actual.position[i])+sum(matrix[i][j]*(float(p[j])-origin[j]) for j in range(3)) for i in range(3)]
    points=[transform(p) for p in predicted['points']];box=bounds(points);center=transform(predicted['center'])
    supported=[p for p in observed['points'] if all(box[i][0]-.020<=float(p[i])<=box[i][1]+.020 for i in range(3))]
    ratio=len(supported)/max(1,len(observed['points']))
    result.setdefault('held_model_updates',[]).append({'step':control['ticks'],'source':'previous accepted RGB-D transformed by measured robot motion, checked against fresh visible points','fresh_points':len(observed['points']),'compatible_points':len(supported),'compatible_fraction':ratio,'tracked_center':center,'visible_center':observed['center']})
    if ratio<.60:return observed
    coverage=min((observed['box'][i][1]-observed['box'][i][0])/max(.001,box[i][1]-box[i][0]) for i in range(3))
    if observed['score']>=.35 and coverage>=.65:
        retained=[p for p in points if all(observed['box'][i][0]-.010<=p[i]<=observed['box'][i][1]+.010 for i in range(3))]
        points=retained+observed['points']
        model={**observed,'points':points,'box':bounds(points),'center':list(observed['center']),'query':'mug (fresh RGB-D revalidated model)','observed_step':min(predicted.get('observed_step',control['ticks']),control['ticks'])}
        result.setdefault('held_surface_revalidation',[]).append({'step':control['ticks'],'coverage_ratio':coverage,'previous_points':len(predicted['points']),'retained_points':len(retained),'fresh_points':len(observed['points']),'new_center':model['center']})
        publish_cloud(model,'cup');return model
    # Keep a stable reference centre when the external image clips the cup.
    # Fresh visible surface points enlarge occupancy; provenance remains explicit.
    points+=supported
    model={**observed,'points':points,'box':bounds(points),'center':center,'query':'mug (tracked RGB-D surface model)','observed_step':predicted.get('observed_step',control['ticks'])}
    publish_cloud(model,'cup');return model


def select_entry_orientation(cup,lifted,interior,door,protected,q,audit):
    # Make room for a held-object rotation above the visually observed table.
    pose=get_robot_state().end_effector_poses['primary'];origin=[float(v) for v in pose.position]
    radius=max(max(distance(p,origin) for p in lifted['points']),max(distance(p,[0.,0.,0.]) for p in robot_hand_offsets(q)))
    rotation_height=max(origin[2],cup['box'][2][0]+radius+.030)
    if rotation_height>origin[2]+.005:
        before=list(origin);origin=origin[:2]+[rotation_height]
        if not move(origin,q,'held_rotation_clearance',strict_columns(protected,.10,.12),.010):return None
        fresh=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
        if fresh is None:return None
        expected=[lifted['center'][i]+origin[i]-before[i] for i in range(3)]
        spans=[lifted['box'][i][1]-lifted['box'][i][0] for i in range(3)]
        local=[p for p in fresh['points'] if all(abs(float(p[i])-expected[i])<=.65*spans[i]+.020 for i in range(3))]
        if len(local)<40:return None
        visible={**fresh,'points':local,'box':bounds(local),'center':[quantile([p[i] for p in local],.5) for i in range(3)]}
        lifted=rigid_held_model(lifted,before,q,visible,get_robot_state().end_effector_poses['primary'])
        publish_cloud(lifted,'cup')
        origin=[float(v) for v in get_robot_state().end_effector_poses['primary'].position]
    options=[]
    if audit.get('entry_orientation_search'):audit.setdefault('previous_entry_searches',[]).append(audit['entry_orientation_search'])
    audit['entry_orientation_search']=[]
    rotations=[([1.,0.,0.],0.)]+[(axis,angle) for axis in ([1.,0.,0.],[0.,1.,0.]) for angle in (-5.,5.,-10.,10.,-15.,15.,-30.,30.,-45.,45.,-60.,60.)]
    candidates=[(axis,tilt,yaw) for axis,tilt in rotations for yaw in (0.,-5.,5.,-10.,10.,-15.,15.,-30.,30.,-45.,45.,-60.,60.,-75.,75.,-90.,90.,-120.,120.,180.)]
    candidates.sort(key=lambda item:(abs(item[1])+abs(item[2]),abs(item[2])))
    for axis,tilt_degrees,yaw_degrees in candidates:
        if options and abs(tilt_degrees)+abs(yaw_degrees)>(abs(options[0][6])+abs(options[0][7]))*180/math.pi+5.:break
        tilt=tilt_degrees*math.pi/180.;yaw=yaw_degrees*math.pi/180.
        candidate_q,points=held_orientation(q,lifted['points'],origin,axis,tilt,yaw)
        moved={**lifted,'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)]}
        envelope=measured_transport_envelope(moved,candidate_q)
        columns=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
        if door is not None:
            panel=observed_panel_column(door,envelope)
            if panel is not None:columns.append(panel)
        row={'tilt_axis':axis,'tilt_degrees':tilt_degrees,'yaw_degrees':yaw_degrees,'q':candidate_q}
        audit['entry_orientation_search'].append(row)
        placement=choose_observed_placement(cup,moved,interior,columns,candidate_q,row)
        row['placement']=placement
        if placement is None:continue
        robot_home=Pose(stage_memory['home']['position'],stage_memory['home']['quaternion_wxyz'],frame)
        sweep_radius=max(max(distance(point,origin) for point in lifted['points']),max(distance(point,[0.,0.,0.]) for point in robot_hand_offsets(q)))
        high=max(origin[2],control['observed_appliance']['box'][2][1]+sweep_radius+.040)
        anchors=[list(origin)]+[origin[:2]+[min(high,origin[2]+delta)] for delta in (.040,.080,.120)]+[origin[:2]+[high],[float(robot_home.position[0]),float(robot_home.position[1]),high]]
        anchor=None
        for proposal in anchors:
            before=entry_ik(proposal,q,get_robot_state().joint_positions['primary'])
            rotate_ik=entry_ik(proposal,candidate_q,before.joint_positions if before.ok else get_robot_state().joint_positions['primary'])
            if ik_acceptable(before) and ik_acceptable(rotate_ik):anchor=proposal;break
        if anchor is None:row['reason']='no_reachable_rotation_anchor';continue
        row['rotation_anchor']=anchor
        cost=distance(origin,anchor)+distance(anchor,placement['front'])+.04*(abs(tilt)+abs(yaw))
        options.append((cost,candidate_q,moved,columns,placement,axis,tilt,yaw,anchor))
    if not options:return None
    options.sort(key=lambda item:item[0])
    for cost,candidate_q,moved,columns,placement,axis,tilt,yaw,anchor in options:
        if distance(origin,anchor)>.005:
            envelope=measured_transport_envelope(lifted,q)
            transfer=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
            if door is not None:
                panel=observed_panel_column(door,envelope)
                if panel is not None:transfer.append(panel)
            if not transit(anchor,q,transfer,'carry_to_rotation_anchor'):
                audit['rotation_anchor_failure']='transfer_failed';return None
            actual=get_robot_state().end_effector_poses['primary']
            shift=[float(actual.position[i])-origin[i] for i in range(3)]
            expected=[lifted['center'][i]+shift[i] for i in range(3)]
            fresh=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
            if fresh is None:return None
            span=max(lifted['box'][i][1]-lifted['box'][i][0] for i in range(3))
            local=[point for point in fresh['points'] if distance(point,expected)<span]
            if len(local)<40:return None
            visible={**fresh,'points':local,'box':bounds(local),'center':[quantile([point[i] for point in local],.5) for i in range(3)]}
            lifted=rigid_held_model(lifted,origin,q,visible,actual)
            publish_cloud(lifted,'cup')
            origin=[float(v) for v in actual.position]
            predicted=held_orientation(q,lifted['points'],origin,axis,tilt,yaw)[1]
            moved={**lifted,'points':predicted,'box':bounds(predicted),'center':[quantile([point[i] for point in predicted],.5) for i in range(3)]}
            audit['rotation_anchor_used']=origin
        sweep=[];count=max(1,int(math.ceil((abs(tilt)+abs(yaw))/(10.*math.pi/180.))))
        for k in range(count+1):
            qk,ps=held_orientation(q,lifted['points'],origin,axis,tilt*k/count,yaw*k/count)
            sweep.extend([[float(p[i])-origin[i] for i in range(3)] for p in ps[::max(1,len(ps)//500)]])
            sweep.extend(robot_hand_offsets(qk))
        swept_envelope=[[min(p[i] for p in sweep)-.005,max(p[i] for p in sweep)+.005] for i in range(3)]
        rotation_columns=envelope_columns(protected,swept_envelope,[sweep])
        if not clear_segment(origin,origin,rotation_columns):continue
        if abs(tilt)+abs(yaw)>.001:
            if not move(origin,candidate_q,'orient_held_cup_for_entry',rotation_columns,.015):return None
            intended_q=list(candidate_q)
            attained=get_robot_state().end_effector_poses['primary']
            candidate_q=list(attained.quaternion_wxyz)
            expected=moved['center'];span=max(moved['box'][i][1]-moved['box'][i][0] for i in range(3))
            observed=observe_held(expected,span+.030)
            if observed is None:
                audit['entry_failure']='post_rotation_multiview_localization_failed';return None
            local=[p for p in observed['points'] if distance(p,expected)<span]
            if len(local)<40:return None
            observed={**observed,'points':local,'box':bounds(local),'center':[quantile([p[i] for p in local],.5) for i in range(3)]}
            moved=rigid_held_model(moved,origin,intended_q,observed,attained)
            publish_cloud(moved,'cup')
        envelope=measured_transport_envelope(moved,candidate_q);columns=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
        if door is not None:
            panel=observed_panel_column(door,envelope)
            if panel is not None:columns.append(panel)
        chosen=choose_observed_placement(cup,moved,interior,columns,candidate_q,audit)
        if chosen is not None:
            audit['chosen_entry_rotation']={'tilt_axis':axis,'tilt_degrees':tilt*180/math.pi,'yaw_degrees':yaw*180/math.pi}
            current=get_robot_state().end_effector_poses['primary']
            control['held_tracking']={'model':moved,'pose':{'position':list(current.position),'q':list(current.quaternion_wxyz)},'protected':protected,'door':door,'step':control['ticks']}
            return {'q':candidate_q,'placement':chosen,'columns':columns}
        if abs(tilt)+abs(yaw)>.001 and control['ticks']<TOTAL_ACTION_BUDGET:
            audit.setdefault('post_rotation_replans',[]).append({'step':control['ticks'],'observed':summary(moved),'quaternion':candidate_q})
            return select_entry_orientation(cup,moved,interior,door,protected,candidate_q,audit)
    return None





def support_axes():
    axes=[[0.,0.,1.]]
    for degrees in range(0,180,15):
        a=degrees*math.pi/180.;x,y=math.cos(a),math.sin(a)
        axes.append([x,y,0.])
        axes.append([x/math.sqrt(2),y/math.sqrt(2),1/math.sqrt(2)])
        axes.append([x/math.sqrt(2),y/math.sqrt(2),-1/math.sqrt(2)])
    return axes


def tcp_forbidden_polytopes(vertices,components,padding=.015):
    axes=support_axes()
    if components is not control.get('projection_components'):
        projected=[]
        for points in components:
            slabs=[]
            for x,y,z in axes:
                values=[p[0]*x+p[1]*y+p[2]*z for p in points]
                slabs.append([min(values),max(values)])
            center=[sum(p[i] for p in points)/len(points) for i in range(3)]
            projected.append((slabs,center))
        control['projection_components']=components;control['component_projections']=projected
    obstacle=[]
    for x,y,z in axes:
        values=[float(p[0])*x+float(p[1])*y+float(p[2])*z for p in vertices]
        obstacle.append([min(values),max(values)])
    center=[sum(float(p[i]) for p in vertices)/len(vertices) for i in range(3)]
    return [{'slabs':[{'axis':axis,'low':o[0]-v[1]-padding-.005,'high':o[1]-v[0]+padding+.005} for axis,o,v in zip(axes,obstacle,slabs)],'interior_point':[center[i]-c[i] for i in range(3)]} for slabs,c in control['component_projections']]


def polytope_segment_hits(start,finish,polytope):
    enter,leave=0.,1.
    for slab in polytope['slabs']:
        axis=slab['axis'];a=sum(float(start[i])*axis[i] for i in range(3));b=sum(float(finish[i])*axis[i] for i in range(3))
        d=b-a;low,high=slab['low'],slab['high']
        if abs(d)<1e-9:
            if a<low or a>high:return False
        else:
            first,second=(low-a)/d,(high-a)/d
            enter=max(enter,min(first,second));leave=min(leave,max(first,second))
            if enter>leave:return False
    return True


def envelope_columns(objects,envelope,components=None):
    if components is None:components=control.get('transport_support_components')
    columns=[]
    for obj in objects:
        column={'xy':[[obj['box'][i][0]-envelope[i][1]-.015,obj['box'][i][1]-envelope[i][0]+.015] for i in range(2)],
                'ceiling':obj['box'][2][1]-envelope[2][0]+.015,'role':'official_protected_object'}
        if components:
            vertices=[[x,y,z] for x in obj['box'][0] for y in obj['box'][1] for z in obj['box'][2]]
            column['polytopes']=tcp_forbidden_polytopes(vertices,components)
            column['geometry']='3D conservative TCP exclusions; separate robot hand and observed held cloud'
        columns.append(column)
    return columns



def fit_observed_vertical_plane(door):
    if door.get('_vertical_plane_fit') is not None:return door['_vertical_plane_fit']
    pts = door['points']
    stride = max(1, len(pts)//90)
    samples = [pts[i] for i in range(0, len(pts), stride)][:90]
    span = max(door['box'][i][1]-door['box'][i][0] for i in range(2))
    candidates = []
    for k in range(70):
        a, b = samples[k%len(samples)], samples[(k*17+29)%len(samples)]
        d = [float(b[i])-float(a[i]) for i in range(2)]
        norm = math.sqrt(sum(v*v for v in d))
        if norm < .25*span:
            continue
        tangent = [v/norm for v in d]
        normal = [-tangent[1], tangent[0]]
        inliers = [p for p in pts if abs(sum((float(p[i])-float(a[i]))*normal[i] for i in range(2))) < .008]
        if len(inliers) >= 40:
            candidates.append((len(inliers), tangent, normal, inliers))
    if not candidates:
        return None
    candidates.sort(key=lambda item: -item[0])
    door['_vertical_plane_fit']=candidates[0]
    return candidates[0]


def observed_panel_column(door, envelope):
    # Robust vertical-plane fitting to current segmented RGB-D points. The
    # slab width, depth and height all come from these observations, never CAD.
    fitted=fit_observed_vertical_plane(door)
    if fitted is None:return None
    count,tangent,normal,inliers=fitted
    origin = [quantile([p[i] for p in inliers], .5) for i in range(2)]
    axes = [tangent, normal]
    projected = [[sum((float(p[i])-origin[i])*axis[i] for i in range(2)) for p in inliers] for axis in axes]
    footprint = []
    for axis in axes:
        support=control.get('transport_support_points')
        values=([p[0]*axis[0]+p[1]*axis[1] for p in support] if support else
                [a*axis[0]+b*axis[1] for a in envelope[0] for b in envelope[1]])
        footprint.append([min(values), max(values)])
    box = [[quantile(values, .02)-footprint[i][1]-.010,
            quantile(values, .98)-footprint[i][0]+.010] for i, values in enumerate(projected)]
    if not door.get('_plane_published'):
        publish_cloud({**door,'points':inliers},'door');door['_plane_published']=True
    column = {'xy': box, 'axes': axes, 'origin': origin,
              'ceiling': quantile([p[2] for p in inliers], .98)-envelope[2][0]+.015,
              'role': 'observed_door_routing_only', 'observed_inlier_points': count}
    components=control.get('transport_support_components')
    if components:
        depth=[[quantile(values,.02),quantile(values,.98)] for values in projected]
        zrange=[quantile([p[2] for p in inliers],.02),quantile([p[2] for p in inliers],.98)]
        vertices=[[origin[0]+a*axes[0][0]+b*axes[1][0],origin[1]+a*axes[0][1]+b*axes[1][1],z]
                  for a in depth[0] for b in depth[1] for z in zrange]
        column['polytopes']=tcp_forbidden_polytopes(vertices,components,.015)
        column['geometry']='3D TCP exclusions from observed vertical-plane inliers'
    result['observed_door_model'] = {'public_mask': summary(door), 'routing_column': column,
                                     'source': 'current RGB-D vertical-plane fit; not an official safety constraint'}
    return column


def point_box_gap(point,box):
    return math.sqrt(sum(max(0.,box[i][0]-point[i],point[i]-box[i][1])**2 for i in range(2)))


def observed_opening_geometry(door,appliance):
    # Zero payload returns the fitted observed panel frame, not a known hinge.
    panel=observed_panel_column(door,[[0.,0.],[0.,0.],[0.,0.]])
    if panel is None:return None
    origin=panel['origin'];tangent,normal=panel['axes']
    endpoints=[[origin[i]+u*tangent[i] for i in range(2)] for u in (panel['xy'][0][0]+.010,panel['xy'][0][1]-.010)]
    gaps=[point_box_gap(p,appliance['box']) for p in endpoints]
    free=0 if gaps[0]>=gaps[1] else 1
    hinge=1-free
    outward=list(normal)
    toward=[appliance['center'][i]-origin[i] for i in range(2)]
    if sum(outward[i]*toward[i] for i in range(2))>0:outward=[-v for v in outward]
    intended=[.8*endpoints[free][i]+.2*endpoints[hinge][i] for i in range(2)]
    high=quantile([p[2] for p in door['points']],.80)
    top=[p for p in door['points'] if float(p[2])>=high]
    near=sorted(top,key=lambda p:distance([float(p[0]),float(p[1])],intended))[:max(10,len(top)//8)]
    if not near:return None
    contact=[quantile([p[i] for p in near],.5) for i in range(3)]
    return {'origin':origin,'normal':outward,'free_edge':endpoints[free],'attachment_edge_estimate':endpoints[hinge],
            'free_edge_gap':gaps[free],'contact':contact,'door':summary(door),
            'basis':'RGB-D plane and attachment to observed housing; no hinge truth or known dimensions'}


def preopen_observed_door(appliance,initial_door,protected):
    result['preopen_attempts']=[]
    door=initial_door
    if door is None:return False
    first=observed_opening_geometry(door,appliance)
    if first is None:return False
    reference_gap=first['free_edge_gap']
    for attempt in range(4):
        geometry=observed_opening_geometry(door,appliance)
        if geometry is None:return False
        row={'before':geometry,'start_step':control['ticks']}
        result['preopen_attempts'].append(row)
        outward=geometry['normal']
        chosen=None
        if not grip(False):return False
        for tilt in (40.,55.):
            angle=tilt*math.pi/180.
            q=approach_quaternion(outward,angle)
            axis=[outward[0]*math.cos(angle),outward[1]*math.cos(angle),-math.sin(angle)]
            contact=[geometry['contact'][i]-.015*axis[i] for i in range(3)]
            pre=[contact[i]-.060*axis[i] for i in range(3)]
            columns=empty_hand_columns(protected,q)
            if not clear_segment(pre,contact,columns):continue
            seed=get_robot_state().joint_positions['primary']
            before=solve_ik(Pose(pre,q,frame),seed_joints=seed)
            after=solve_ik(Pose(contact,q,frame),seed_joints=before.joint_positions if before.ok else seed)
            if ik_acceptable(before) and ik_acceptable(after):
                chosen={'pre':pre,'contact':contact,'q':q,'columns':columns,'axis':axis,'tilt':tilt}
                break
        row['candidate']=chosen
        if chosen is None:
            row['reason']='no_reachable_protected_free_contact'
            return False
        current=get_robot_state().end_effector_poses['primary']
        sweep=hand_rotation_columns(protected,current.quaternion_wxyz,chosen['q'])
        if not move(list(current.position),chosen['q'],'preopen_orient_in_place',sweep,.015):
            row['reason']='orientation_failed'
            return False
        chosen['columns']=empty_hand_columns(protected,get_robot_state().end_effector_poses['primary'].quaternion_wxyz)
        if not transit(chosen['pre'],chosen['q'],chosen['columns'],'preopen_approach'):
            row['reason']='approach_failed'
            return False
        if not move(chosen['contact'],chosen['q'],'preopen_contact',chosen['columns'],.008):
            row['reason']='contact_failed'
            return False
        # Follow a short arc around the RGB-D attachment-edge estimate.
        # Its radius and centre are observations, not simulator hinge values.
        attachment=geometry['attachment_edge_estimate']
        radial=[chosen['contact'][i]-attachment[i] for i in range(2)]
        sign=1. if (-radial[1]*outward[0]+radial[0]*outward[1])>0 else -1.
        row['push_reached']=True;row['push_arc_targets']=[]
        for arc_degrees in (5.,10.,15.,20.,25.):
            angle=sign*arc_degrees*math.pi/180.;c,s=math.cos(angle),math.sin(angle)
            push=[attachment[0]+c*radial[0]-s*radial[1],attachment[1]+s*radial[0]+c*radial[1],chosen['contact'][2]]
            row['push_arc_targets'].append(push)
            if not move(push,chosen['q'],'preopen_push_arc',chosen['columns'],.006):
                row['push_reached']=False;break
        if control['stopped']:return False
        current=get_robot_state().end_effector_poses['primary']
        retreat=[float(current.position[i])-.065*chosen['axis'][i] for i in range(3)]
        retreat[2]+=.025
        if not move(retreat,chosen['q'],'preopen_retreat',chosen['columns']):
            row['reason']='retreat_failed'
            return False
        fresh=observe_region(('open microwave door','microwave door'),'initial_door_geometry')
        if fresh is None:
            row['reason']='door_reobservation_failed'
            return False
        new=observed_opening_geometry(fresh,appliance)
        if new is None:
            row['reason']='door_plane_reobservation_failed'
            return False
        row['after']=new
        gain=sum((new['free_edge'][i]-first['free_edge'][i])*first['normal'][i] for i in range(2))
        alignment=abs(sum(first['normal'][i]*new['normal'][i] for i in range(2)))
        angle=math.acos(max(-1.,min(1.,alignment)))*180./math.pi
        row.update(observed_outward_edge_displacement_m=gain,observed_plane_rotation_deg=angle,end_step=control['ticks'])
        if gain>=.030 and angle>=15.:
            row['reason']='opening_increase_visually_verified'
            result['opening_verification']={'outward_edge_displacement_m':gain,'panel_rotation_deg':angle,'source':'before/after accepted RGB-D door planes; no joint truth'}
            result['preopen_verified']=True
            control['opened_door']=fresh
            return True
        row['reason']='opening_increase_not_verified'
        door=fresh
    result['preopen_verified']=False
    return False


result['status'] = run_stage()
result['control_steps'] = control['ticks']
control['route_status']='ENDED: '+result['status']

