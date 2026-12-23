import json
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import time
from pathlib import Path
import numpy as np
import pytest
from usrp_studio import qt_compat
from PySide6 import QtWidgets,QtCore,QtGui
from usrp_studio import gui
from usrp_studio.plan import Plan


@pytest.fixture(scope='module')
def app():
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    qt_compat.configure_fonts()
    app.setStyle('Fusion')
    yield app


@pytest.fixture
def window(app,tmp_path,monkeypatch):
    monkeypatch.setattr(gui,'app_folder',lambda:tmp_path)
    window=gui.MainWindow()
    window.backend.setCurrentIndex(0)
    window.messages=[]
    window.message=window.messages.append
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()


def test_all_pages_render_and_plan_edits_apply(app,window,tmp_path):
    assert window.windowTitle()=="USRP Studio"
    assert window.task_table.rowCount()==0
    assert window.last_data is None
    assert '等待接收' in window.preview_source.text()
    for index in range(window.pages.count()):
        window.switch_page(index)
        app.processEvents()
        assert window.pages.currentIndex()==index
        assert window.grab().save(str(tmp_path/f'page_{index}.png'))
    window.restore_standard()
    assert window.task_table.rowCount()==360
    window.rate_input.multiple_edit.setText('20k')
    window.repetitions.setValue(2)
    window.duration.setValue(.1)
    window.apply_plan()
    assert window.task_table.rowCount()==24
    assert window.plan.duration==.1
    assert not window.messages


def test_single_condition_uses_one_modulation_and_an_editable_rate(app,window):
    assert window._acquisition_mode=='single'
    combo=window.format_choice.single_combo
    for i in range(combo.count()):
        combo.setCurrentIndex(i)
        assert window.read_plan().modulations==[combo.currentData()]
    window.rate_input.single_spin.setValue(250)
    plan=window.read_plan()
    assert plan.rates==[250000] and len(plan.tasks())==1
    assert not hasattr(window,'monitor_rate') and not hasattr(window,'monitor_modulation')


def test_mode_switch_keeps_settings_cards_and_rate_in_place(app,window):
    window.switch_page(window.settings_index)
    page=window.pages.widget(window.settings_index).widget()
    assert not any(edit.placeholderText()=='计划名称' for edit in page.findChildren(QtWidgets.QLineEdit))

    def geometry():
        for _ in range(4):
            app.processEvents()
        cards={title.text():title.parentWidget().geometry().getRect()
               for title in page.findChildren(QtWidgets.QLabel,'CardTitle')}
        assert cards['信号'][1::2]==cards['采集'][1::2]
        assert abs(cards['信号'][2]-cards['采集'][2])<=1
        wave_fields=[c.geometry().getRect() for c in window._numbers[3:]]
        return cards,window.rate_input.geometry().getRect(),wave_fields

    for size in ((1480,960),(1080,700),(1720,1040)):
        window.resize(*size)
        single=geometry()
        window.scan_mode_button.click()
        assert window.scan_mode_button.text()=='导入任务'
        assert not window.format_choice.values() and not window.rate_input.multiple_edit.text()
        assert not window.distance_editor.rows
        assert all(not c.text().strip() and not c.isEnabled() for c in window._numbers)
        assert not window.apply_button.isEnabled()
        assert geometry()==single
        assert all(control.isVisible() for control in window.format_choice.multiple.values())
        window.single_mode_button.click()
        assert window.read_plan().name=='添加任务'
        assert geometry()==single
        assert window.format_choice.single_combo.isVisible()


def test_import_rate_units_and_edit_round_trip(app,window):
    window.restore_standard()
    edit=window.rate_input.multiple_edit
    assert edit.text()=='20.000 kS/s, 400.000 kS/s, 1000.000 kS/s'
    assert window.read_plan().rates==[20000,400000,1000000]
    edit.setText('20000，400k；1 MS/s 312.500 kS/s')
    edit.editingFinished.emit()
    assert edit.text()=='20.000 kS/s, 400.000 kS/s, 1000.000 kS/s, 312.500 kS/s'
    assert window.read_plan().rates==[20000,400000,1000000,312500]
    window.set_acquisition_mode('single')
    window.set_acquisition_mode('scan')
    assert window.read_plan().rates==[20000,400000,1000000,312500]
    window.clear_plan()
    assert edit.text()=='' and edit.placeholderText()=='kS/s'


def test_waveform_stable_for_import_and_extra_distances(app,window):
    window.switch_page(window.settings_index)
    editor=window.distance_editor
    def geometry():
        for _ in range(5):app.processEvents()
        return [c.geometry().getRect() for c in (window.carrier.parentWidget(),*window._numbers[3:])]
    for size in ((1080,700),(1480,960),(1720,1040)):
        window.resize(*size)
        single=geometry()
        window.restore_standard()
        assert geometry()==single
        for _ in range(3):editor.add_button.click()
        assert geometry()==single
        bar=editor.scroll.verticalScrollBar()
        assert bar.value()==bar.maximum()>0
        window.single_mode_button.click()
        assert geometry()==single
        window.scan_mode_button.click()
        assert geometry()==single
        assert len(editor.rows)==5 and bar.value()==0
        window.single_mode_button.click()


def test_batch_scan_uses_entered_rates_and_returns_to_single_condition(app,window):
    window.apply_plan()
    window._load_import(Plan(rates=[400000],modulations=['QPSK'],distances=[1],repetitions=1))
    for i,control in enumerate(window.format_choice.multiple.values()):control.setChecked(i<2)
    window.rate_input.multiple_edit.setText('20k, 500k')
    window.distance_editor.add_row(distance=2.5)
    assert len(window.read_plan().tasks())==8
    window.set_acquisition_mode('single')
    assert window.task_table.rowCount()==1
    plan=window.read_plan()
    assert len(plan.modulations)==len(plan.rates)==len(plan.distances)==1
    window.restore_standard()
    assert window._acquisition_mode=='scan' and window.task_table.rowCount()==360


def test_clear_imported_plan_returns_to_empty_and_requires_import(app,window,tmp_path,monkeypatch):
    path=tmp_path/'plan.json'
    imported=Plan(name='导入计划',rates=[400000,1000000],modulations=['QPSK'],distances=[1],
                  repetitions=1,gains={'1':{'tx':12,'rx':5}})
    content=json.dumps(imported.to_dict())
    path.write_text(content,encoding='utf-8')
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args: (str(path),'JSON'))
    window.import_plan()
    assert window.task_table.rowCount()==2
    assert window.read_plan().name==imported.name
    exported=tmp_path/'exported.json'
    monkeypatch.setattr(QtWidgets.QFileDialog,'getSaveFileName',lambda *args:(str(exported),'JSON'))
    window.export_plan()
    assert json.loads(exported.read_text(encoding='utf-8-sig'))['name']==imported.name
    window.stop_button.setEnabled(True)
    window.clear_plan()
    assert window.task_table.rowCount()==2
    assert '请先停止' in window.messages.pop()
    window.stop_button.setEnabled(False)

    window.clear_plan_button.click()
    assert window.plan is None and window.task_table.rowCount()==0
    assert window.progress_text.text()=='0 / 0'
    assert not window.start_button.isEnabled()
    assert window.monitor_button.isEnabled()
    assert all(not c.text().strip() for c in window._numbers)
    assert not window.distance_editor.rows
    with pytest.raises(ValueError,match='导入'):window.read_plan()
    assert path.read_text(encoding='utf-8')==content
    window.start_plan()
    assert window.controller is None
    assert '请先导入' in window.messages.pop()

    window.set_acquisition_mode('single')
    assert window.plan is None and window.task_table.rowCount()==0
    window.apply_plan()
    assert window.task_table.rowCount()==1 and window.start_button.isEnabled()
    window.clear_plan()
    window.import_plan()
    assert window.task_table.rowCount()==2 and window.start_button.isEnabled()


def test_navigation_is_exclusive(app,window):
    assert window.navigation[2].isChecked() and window.task_table.isVisible()
    expected = [
        ("settings", "设置", window.single_mode_button),
        ("plug", "设备", window.topology),
        ("dashboard", "采集", window.start_button),
        ("folder", "数据", window.result_table),
        ("recognition", "识别", window.inference_page.run),
    ]
    assert len(window.navigation) == window.pages.count() == len(expected)
    for index, (icon, title, control) in enumerate(expected):
        button = window.navigation[index]
        assert button.base_icon == icon and button.toolTip() == title
        button.click()
        assert sum(b.isChecked() for b in window.navigation)==1
        assert window.pages.currentIndex()==index
        assert control.isVisible() and button.isChecked()


def test_custom_distance_and_gain_rows_round_trip_without_presets(app,window):
    controls=window.distance_editor.rows[0]
    controls['tx'].setValue(12);controls['rx'].setValue(5);controls['distance'].setValue(2.5)
    plan=window.read_plan()
    assert plan.distances==[2.5] and plan.gains['2.5']=={'tx':12,'rx':5}
    window.distance_editor.add_row(distance=7.2,gains={'tx':8,'rx':3})
    window.plan=Plan.from_dict(window.read_plan().to_dict());window._populate_plan()
    plan=window.read_plan()
    assert plan.distances==[2.5,7.2] and plan.gains['7.2']=={'tx':8,'rx':3}
    second=window.distance_editor.rows[1]
    second['distance'].setValue(2.5)
    with pytest.raises(ValueError,match='重复'):window.read_plan()
    window.distance_editor.remove_row(second)
    assert window.read_plan().distances==[2.5]


@pytest.mark.parametrize('invalid',['','0','-1, 2','20k, 20000','hello','12345'])
def test_invalid_entered_rate_lists_are_rejected(app,window,invalid):
    window.restore_standard();window.rate_input.multiple_edit.setText(invalid)
    with pytest.raises(ValueError):window.read_plan()


def test_custom_distance_runs_through_capture_and_distance_confirmation(app,window):
    configure_small_plan(window,duration=.02)
    window.distance_editor.rows[0]['distance'].setValue(2.5)
    window.clear_plan();window.apply_plan()
    confirmed=[]
    def event(value):
        if value['kind']=='state' and value['state']=='distance':
            confirmed.append(value['distance']);window.pause_resume()
    window.bridge.event.connect(event)
    window.start_plan();wait_for_plan(app,window)
    assert window.controller.state=='completed' and confirmed==[2.5]
    assert window.result_rows[0]['task']['distance']==2.5
    assert not window.messages


def test_queue_append_preserves_groups_through_execution(app,window):
    window.switch_page(window.settings_index)
    assert not window.task_table.rowCount() and not window.start_button.isEnabled()
    assert window.settings_table.model() is window.task_table.model()
    window.rate_input.single_spin.setValue(20)
    window.duration.setValue(.02)
    window.settle.setValue(.01)
    window.repetitions.setValue(2)
    first=window.distance_editor.rows[0]
    first['tx'].setValue(12)
    first['rx'].setValue(5)
    window.apply_button.click()
    assert window.pages.currentIndex()==window.settings_index
    assert window.task_table.rowCount()==2
    assert window.task_table.item(1,4).text()=='2/2'
    window.rate_input.single_spin.setValue(400)
    window.duration.setValue(.03)
    window.settle.setValue(.02)
    window.repetitions.setValue(1)
    window.format_choice.single_combo.setCurrentText('BPSK')
    first['tx'].setValue(7)
    window.distance_editor.add_button.click()
    second=window.distance_editor.rows[1]
    second['distance'].setValue(2.5)
    second['rx'].setValue(3)
    window.apply_button.click()
    assert window.task_table.rowCount()==4 and window.task_table.item(2,4).text()=='1/1'
    expected=window.plan.tasks()
    assert [t['task_id'] for t in expected]==[f'task_{i:04d}' for i in range(1,5)]
    assert [(t['modulation'],t['rate'],t['distance'],t['gains']['tx'],t['gains']['rx'],
             t['settle_seconds'],t['duration']) for t in expected]==[
        ('QPSK',20000,1,12,5,.01,.02),('QPSK',20000,1,12,5,.01,.02),
        ('BPSK',400000,1,7,5,.02,.03),('BPSK',400000,2.5,7,3,.02,.03)]
    second['remove'].click()
    first['remove'].click()
    assert not window.distance_editor.rows
    window.apply_button.click()
    assert '距离' in window.messages.pop() and window.plan.tasks()==expected
    confirmed=[]
    def event(value):
        if value['kind']=='state' and value['state']=='distance':
            confirmed.append(value['distance']);window.pause_resume()
    window.bridge.event.connect(event)
    window.switch_page(window.dashboard_index)
    window.start_button.click()
    wait_for_plan(app,window)
    assert confirmed==[1,2.5]
    for record in window.result_rows[:2]:
        assert [p.name for p in Path(record['folder']).glob('*.npy')]==['baseband_20k.npy']
    assert [row['task'] for row in window.result_rows]==expected
    assert window.controller.state=='completed' and not window.messages
    model=window.settings_table.model()
    assert all(model.index(i,7).data()=='100%' for i in range(4))


def click_task_cell(app,window,row,column=None):
    from PySide6.QtTest import QTest
    view=window.settings_table
    col=window.REMOVE_COLUMN if column is None else column
    model_index=view.model().index(row,col)
    assert model_index.isValid() and not view.isColumnHidden(col)
    view.scrollTo(model_index)
    app.processEvents()
    pos=view.visualRect(model_index).center()
    assert view.indexAt(pos)==model_index
    QTest.mouseClick(view.viewport(),QtCore.Qt.MouseButton.LeftButton,pos=pos)
    app.processEvents()


def test_remove_manual_row_keeps_draft_and_other_groups(app,window):
    window.switch_page(window.settings_index)
    window.repetitions.setValue(3)
    window.apply_button.click()
    window.repetitions.setValue(1)
    window.format_choice.single_combo.setCurrentText('BPSK')
    window.apply_button.click()
    window.duration.setValue(4)
    assert window.task_table.isColumnHidden(window.REMOVE_COLUMN)
    click_task_cell(app,window,1,2)
    assert window.task_table.rowCount()==4
    click_task_cell(app,window,1)
    assert window.duration.value()==4
    assert [t['modulation'] for t in window.plan.tasks()]==['QPSK','QPSK','BPSK']
    assert [window.task_table.item(i,4).text() for i in range(3)]==['1/2','2/2','1/1']
    assert [window.task_table.item(i,0).text() for i in range(3)]==['1','2','3']
    assert window.stat_values[0].text()=='3' and '60 秒' in window.plan_summary.text()
    window.stop_button.setEnabled(True)
    click_task_cell(app,window,2)
    assert window.task_table.rowCount()==3 and '停止' in window.messages.pop()
    window.stop_button.setEnabled(False)
    for row in (2,0,0):
        click_task_cell(app,window,row)
    assert not window.task_table.rowCount() and window.plan is None
    assert not window.start_button.isEnabled() and not window.export_button.isEnabled()
    window.apply_button.click()
    assert window.plan.tasks()[0]['duration']==4 and not window.messages


def test_remove_imported_condition_survives_export_and_execution(app,window,tmp_path,monkeypatch):
    window.switch_page(window.settings_index)
    window.apply_button.click()
    manual=window.plan.tasks()
    original=Plan(rates=[20000,400000],modulations=['BPSK','16QAM'],distances=[1],
                  repetitions=2,settle_seconds=0,duration=.02)
    source=tmp_path/'original.json'
    content=json.dumps(original.to_dict())
    source.write_text(content)
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(source),'JSON'))
    window.scan_mode_button.click()
    window.import_button.click()
    window.duration.setValue(.03)
    for row in (2,2,4):
        click_task_cell(app,window,row)
    expected=[(20000,'BPSK',1),(20000,'BPSK',2),(400000,'BPSK',1),
              (400000,'BPSK',2),(400000,'16QAM',1)]
    assert window._reps==[2,2,2,2,1] and window.duration.value()==.03
    assert all(t['duration']==.03 for t in window.plan.tasks())
    assert window.read_plan().tasks()==window.plan.tasks()
    window.apply_button.click()
    window.single_mode_button.click()
    assert window.plan.tasks()==manual
    window.scan_mode_button.click()
    out=tmp_path/'edited.json'
    monkeypatch.setattr(QtWidgets.QFileDialog,'getSaveFileName',lambda *args:(str(out),'JSON'))
    window.export_button.click()
    assert source.read_text()==content
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(out),'JSON'))
    window.import_button.click()
    tasks=window.plan.tasks()
    assert [(t['rate'],t['modulation'],t['repetition']) for t in tasks]==expected
    assert [t['task_id'] for t in tasks]==[f'task_{i:04d}' for i in range(1,6)]
    window.bridge.event.connect(lambda e:window.pause_resume() if e.get('state')=='distance' else None)
    window.start_plan()
    wait_for_plan(app,window)
    assert window.controller.state=='completed'
    assert [row['task'] for row in window.result_rows]==tasks
    assert not window.messages


def test_remove_group_in_import_maintains_selected_editor(app,window):
    window.switch_page(window.settings_index)
    window._load_import(gui.PlanQueue([Plan(rates=[400000],distances=[1],modulations=[mod],repetitions=1,duration=i)
                                       for i,mod in enumerate(['QPSK','16QAM','BPSK'],1)]))
    click_task_cell(app,window,1,1)
    window.alpha.setValue(.3)
    click_task_cell(app,window,0)
    assert window._import_index==0 and window.alpha.value()==.3
    assert window.format_choice.values()==['16QAM']
    click_task_cell(app,window,0)
    assert window.format_choice.values()==['BPSK'] and window.task_table.rowCount()==1
    click_task_cell(app,window,0)
    assert window.plan is None and not window.task_table.rowCount()
    assert not window.format_choice.values() and not hasattr(window,'group_picker')
    assert not window.messages


def test_multiple_group_import_export_and_mode_isolation(app,window,tmp_path,monkeypatch):
    window.switch_page(window.settings_index)
    window.apply_button.click()
    window.format_choice.single_combo.setCurrentText('64QAM')
    window.rate_input.single_spin.setValue(1000)
    window.distance_editor.rows[0]['distance'].setValue(5)
    window.apply_button.click()
    manual=window.plan.tasks()
    path=tmp_path/'queue.json'
    monkeypatch.setattr(QtWidgets.QFileDialog,'getSaveFileName',lambda *args:(str(path),'JSON'))
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(path),'JSON'))
    window.export_button.click()
    assert Plan.from_dict(json.loads(path.read_text(encoding='utf-8-sig'))).tasks()==manual
    window.scan_mode_button.click()
    assert window.plan is None and not window.settings_table.model().rowCount()
    window.import_button.click()
    assert window.plan.tasks()==manual and not hasattr(window,'group_picker')
    click_task_cell(app,window,1,1)
    assert window.format_choice.values()==['64QAM'] and window.rate_input.values()==[1000000]
    assert all(c.text() and c.isEnabled() for c in window._numbers)
    window.distance_editor.add_button.click()
    window.distance_editor.rows[-1]['tx'].setValue(9)
    window.apply_button.click()
    assert [t['distance'] for t in window.plan.tasks()]==[1,5,6]
    assert window.plan.tasks()[-1]['gains']['tx']==9
    window.distance_editor.rows[0]['remove'].click()
    window.apply_button.click()
    imported=window.plan.tasks()
    assert [t['distance'] for t in imported]==[1,6]
    window.single_mode_button.click()
    assert window.plan.tasks()==manual and window.read_plan().distances==[5]
    window.scan_mode_button.click()
    assert window.plan.tasks()==imported and window.read_plan().distances==[6]
    assert not window.messages
    path.write_text('{}')
    window.import_button.click()
    assert '导入失败' in window.messages.pop() and window.plan.tasks()==imported
    window.clear_plan_button.click()
    assert not window.distance_editor.rows and not window.format_choice.values()
    assert not window.rate_input.multiple_edit.text() and not hasattr(window,'group_picker')
    window.single_mode_button.click()
    assert window.plan.tasks()==manual


def test_import_cancel_and_single_file_remain_in_import_tab(app,window,tmp_path,monkeypatch):
    window.scan_mode_button.click()
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:('',''))
    window.import_button.click()
    assert window.plan is None and all(not c.text() for c in window._numbers)
    path=tmp_path/'example.json'
    p=Plan(rates=[400000],modulations=['BPSK'],distances=[1],repetitions=3,duration=2)
    path.write_text(json.dumps({'plan':p.to_dict()}))
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(path),'JSON'))
    window.import_button.click()
    assert window.scan_mode_button.isChecked() and window.repetitions.value()==3
    assert window.duration.value()==2 and window.task_table.rowCount()==3
    assert window.rate_input.multiple_edit.text()==window.rate_input.single_spin.text()=='400.000 kS/s'
    assert window.distance_editor.rows[0]['distance'].value()==1
    assert not window.messages


def test_gui_runs_network_demo_end_to_end(app,window):
    capture_buttons=[]
    def observed(event):
        if event['kind']=='state' and event['state']=='capturing':
            capture_buttons.append(window.pause_button.toolTip())
    window.bridge.event.connect(observed)
    window.run_demo()
    assert window.pages.currentIndex() == window.dashboard_index
    assert not window.pages.widget(window.settings_index).isEnabled()
    assert not window.pages.widget(window.devices_index).isEnabled()
    assert window.stop_button.isEnabled() and window.pause_button.isEnabled()
    deadline=time.monotonic()+35
    while time.monotonic()<deadline:
        app.processEvents()
        time.sleep(.02)
        if window.controller and window.controller.thread and not window.controller.thread.is_alive():
            app.processEvents()
            break
    assert window.controller.state=='completed'
    assert window.completed_count==18
    assert window.result_table.rowCount()==18
    assert window.total_progress.value()==1000
    assert window.start_button.isEnabled()
    assert window.pages.widget(window.settings_index).isEnabled()
    assert window.pages.widget(window.devices_index).isEnabled()
    assert not window.messages
    assert len(capture_buttons)==18 and set(capture_buttons)=={'暂停'}
    window.switch_page(window.data_index)
    window.open_result(0,0)
    assert window.pages.currentIndex() == window.dashboard_index
    assert '文件预览' in window.preview_source.text()
    assert not window.messages


def wait_for_plan(app,window,timeout=30):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        app.processEvents()
        if window.controller and not window.is_running():
            app.processEvents()
            return
        time.sleep(.01)
    pytest.fail(f'GUI plan did not finish: state={getattr(window.controller,"state",None)}, messages={window.messages}, log={window.log_view.toPlainText()[-1800:]}')


def configure_small_plan(window,duration=.1,all_formats=False):
    window.plan=Plan(distances=[1],repetitions=1,duration=duration,
        modulations=Plan().modulations if all_formats else ['QPSK'],
        rates=[20000,400000,1000000] if all_formats else [20000])
    window._populate_plan()
    window.settle.setValue(.05)


def test_received_blocks_refresh_all_views_and_stop_freezes_last_frame(app,window):
    task=Plan(rates=[400000],modulations=['QPSK'],distances=[1],repetitions=1).tasks()[0]
    n=np.arange(8192)
    first=.1*np.exp(2j*np.pi*10000*n/400000)
    second=.2*np.exp(2j*np.pi*30000*n/400000)
    for index,data in enumerate((first,second),1):
        window.handle_event({'kind':'preview','data':data,'rate':400000,'task':task,'source':'实时接收'})
        np.testing.assert_array_equal(window.signal_views.i_curve.getData()[1],data[:400].real)
        np.testing.assert_array_equal(window.signal_views.q_curve.getData()[1],data[:400].imag)
        assert not len(window.signal_views.scatter.data)
        assert window.signal_views.constellation_title.text() == '星座图'
        freq,power=window.signal_views.spectrum.getData()
        assert abs(freq[np.argmax(power)]-(10 if index==1 else 30))<.2
        assert f'第{index}帧' in window.preview_source.text()
        assert '实时接收' in window.preview_source.text()
    window.handle_event({'kind':'finished','state':'stopped'})
    assert '最后一帧已冻结' in window.preview_source.text()
    np.testing.assert_array_equal(window.last_data,second)
    assert not window.receive_live


def test_signal_axes_follow_new_frames_and_ignore_wheel_on_plot_and_axes(app,window,monkeypatch):
    views=window.signal_views
    from usrp_studio.recovery import RecoveryResult
    # Isolate autorange from the receiver's gain normalization.
    monkeypatch.setattr("usrp_studio.gui.recover_constellation",
                        lambda data,rate,task: RecoveryResult(symbols=data[::16], locked=True))
    rng=np.random.default_rng(17)
    task=window.read_plan().tasks()[0]

    def update(count,amplitude,rate):
        data=amplitude*(rng.normal(size=count)+1j*rng.normal(size=count))
        views.update_data(data,rate,task)
        for _ in range(5):app.processEvents()
        return np.array([plot.viewRange() for plot in views.plots])

    small=update(128,.002,20000)
    large=update(8192,.2,1000000)
    assert large[0,0,1]>small[0,0,1]*2  # Time axis follows displayed samples.
    assert np.ptp(large[0,1])>np.ptp(small[0,1])*20
    assert np.ptp(large[1,1])>np.ptp(small[1,1])*20
    assert np.ptp(large[2,0])>np.ptp(small[2,0])*20  # Frequency follows rate.
    assert large[2,1,0]>-130  # No fixed -140 dB fill baseline holding Y open.
    for plot in views.plots:
        before=np.array(plot.viewRange())
        item=plot.getPlotItem()
        for region in (item.getViewBox(),item.getAxis('bottom'),item.getAxis('left')):
            pos=plot.mapFromScene(region.sceneBoundingRect().center())
            wheel=QtGui.QWheelEvent(QtCore.QPointF(pos),
                QtCore.QPointF(plot.viewport().mapToGlobal(pos)),QtCore.QPoint(),
                QtCore.QPoint(0,120),QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,QtCore.Qt.ScrollPhase.NoScrollPhase,False)
            app.sendEvent(plot.viewport(),wheel)
            app.processEvents()
            np.testing.assert_allclose(plot.viewRange(),before)
    smaller=update(128,.002,20000)
    assert np.ptp(smaller[0,1])<np.ptp(large[0,1])/20
    assert np.ptp(smaller[1,1])<np.ptp(large[1,1])/20
    assert np.ptp(smaller[2,0])<np.ptp(large[2,0])/20


def test_live_receive_stall_is_labelled_and_file_cannot_replace_live_data(app,window,monkeypatch):
    task=window.read_plan().tasks()[0]
    data=np.ones(1024,dtype=complex)*.1
    window.handle_event({'kind':'preview','data':data,'rate':20000,'task':task,'source':'实时接收'})
    window.last_receive_update=time.monotonic()-2
    window.update_clock()
    assert '暂未收到新数据' in window.preview_source.text()
    monkeypatch.setattr(window,'is_running',lambda:True)
    window.preview_file()
    assert window.messages and '请先停止采集' in window.messages[-1]
    np.testing.assert_array_equal(window.last_data,data)


def wait_for_simulation(app,window,timeout=8):
    deadline=time.monotonic()+timeout
    while window.simulation is not None and time.monotonic()<deadline:
        app.processEvents()
        time.sleep(.01)
    assert window.simulation is None and not window.is_running()


def test_qpsk_simulation_previews_and_exports_without_plan_or_radio(app,window,tmp_path,monkeypatch):
    window.backend.setCurrentIndex(window.backend.findData('ni'))
    window._probe_timer.stop()
    def unexpected(*args,**kwargs):
        pytest.fail('A local simulation should not start a hardware or network session')
    monkeypatch.setattr(window,'_single_pc_client',unexpected)
    monkeypatch.setattr(window,'current_client',unexpected)
    monkeypatch.setattr(gui,'discover_devices',unexpected)
    window.segments.root=tmp_path
    window.duration.setValue(2)
    window.local_button.click()
    for _ in range(3):app.processEvents()
    assert window.simulation_button.x()>window.local_button.x()
    window.simulation_button.click()
    assert window.simulation is not None and window.is_running()
    assert not window.local_button.isChecked() and not window.local_button.isEnabled()
    assert window.simulation_button.text()=='停止模拟' and window.stop_button.isEnabled()
    assert not window.start_button.isEnabled() and not window.monitor_button.isEnabled()
    assert window.current_title.text()=='QPSK 模拟采集'
    assert window.plan is None and window.controller is None
    wait_for_simulation(app,window)
    window._probe_timer.stop()
    assert window.backend.currentData()=='ni' and window.local_run_server is None
    assert window.receive_frame_count>1 and window.last_rate==400000
    assert window.last_task['modulation']=='QPSK' and window.signal_views.last_recovery.locked
    assert len(window.signal_views.scatter.data)>100
    for curve in (window.signal_views.i_curve,window.signal_views.q_curve,window.signal_views.spectrum):
        assert len(curve.getData()[1])>0
    assert window.simulation_button.text()=='模拟采集' and window.local_button.isEnabled()
    assert not window.stop_button.isEnabled() and not window.start_button.isEnabled()
    assert window.result_table.rowCount()==1 and window.result_table.currentRow()==0
    assert window.result_table.item(0,1).text()=='QPSK' and window.result_table.item(0,5).text()=='仿真'
    folder=Path(window.result_rows[0]['folder'])
    assert folder.is_relative_to(tmp_path/'captures'/'SIMULATION')
    receipt=json.loads((folder/'receipt.json').read_bytes())
    assert receipt['status']=='success' and receipt['metadata']['simulated']
    src=folder/receipt['metadata']['baseband_filename']
    values=np.load(src)
    assert values.shape==(800000,) and values.dtype==np.complex64 and np.isfinite(values).all()
    window.switch_page(window.data_index)
    for kind,panel in window.exports.items():
        assert panel['source'].text()==str(src)
        panel['directory'].setText(str(tmp_path/'out'))
        panel['action'].click()
        deadline=time.monotonic()+12
        while window.busy and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.01)
        assert not window.busy and '已导出 800,000 点' in window.data_status.text()
        output=tmp_path/'out'/f'{src.stem}.{kind}'
        if kind=='npy':
            np.testing.assert_array_equal(np.load(output),values)
        else:
            data=np.loadtxt(output,delimiter=',',skiprows=1,dtype=np.float32)
            np.testing.assert_array_equal(data[:,0],values.real)
            np.testing.assert_array_equal(data[:,1],values.imag)
    window.open_result(0,0)
    assert window.last_task['modulation']=='QPSK' and window.last_rate==400000
    assert not window.messages


def test_simulation_uses_current_settings_and_exports_baseband(app,window,tmp_path):
    (tmp_path/'connection_profile.json').write_text(json.dumps({'save_hardware':True}))
    window._load_profile()
    assert 'save_hardware' not in window.profile_values()
    assert not any('重采样前' in b.text() for b in window.findChildren(QtWidgets.QCheckBox))
    window.rate_input.single_spin.setValue(20)
    window.duration.setValue(.45)
    window.format_choice.single_combo.setCurrentText('16QAM')
    window.simulation_button.click()
    wait_for_simulation(app,window)
    assert window.plan is None and not window.messages
    assert window.last_rate==20000 and window.last_task['duration']==.45
    assert window.last_task['modulation']=='16QAM'
    record=window.result_rows[0]
    folder=Path(record['folder'])
    source=folder/record['metadata']['baseband_filename']
    assert np.load(source).shape==(9000,)
    assert list(folder.glob('*.npy'))==[source] and source.name=='baseband_20k.npy'
    assert all(panel['source'].text()==str(source) for panel in window.exports.values())


def test_simulation_waveform_follows_every_modulation_in_settings(app,window):
    from usrp_studio.dsp import WaveformStream
    window.settle.setValue(0)
    window.duration.setValue(.04)
    combo=window.format_choice.single_combo
    for index in range(combo.count()):
        combo.setCurrentIndex(index)
        modulation=combo.currentData()
        window.simulation_button.click()
        assert window.current_title.text()==f'{modulation} 模拟采集'
        wait_for_simulation(app,window)
        assert not window.messages
        assert window.last_task['modulation']==modulation
        assert window.preview_source.text().startswith(modulation+' · ')
        assert window.result_table.item(index,1).text()==modulation
        record=window.result_rows[index]
        folder=Path(record['folder'])
        assert folder.is_relative_to(Path(window.output_dir.text())/'SIMULATION'/modulation)
        task=json.loads((folder/'receipt.json').read_bytes())['task']
        assert task['modulation']==modulation
        values=np.load(window.exports['npy']['source'].text())
        assert values.shape==(16000,)
        # Compare the saved IQ to the selected format after the simulated receiver's
        # startup samples and carrier offset. Noise and constant phase are allowed.
        reference=WaveformStream(task)
        reference.read(max(1024, task['filter_span']*task['sps']*10))
        expected=reference.read(len(values))*np.exp(2j*np.pi*3*np.arange(len(values))/task['rate'])
        similarity=abs(np.vdot(expected,values))/(np.linalg.norm(expected)*np.linalg.norm(values))
        assert similarity>.99, (modulation,similarity)
        window.open_result(index,0)
        assert window.last_task['modulation']==modulation


def test_simulation_waveform_and_export_match_uncommitted_settings(app,window,tmp_path):
    from usrp_studio.labview_compat import continuous_pn_waveform,root_raised_cosine_taps
    assert window.plan is None
    window.switch_page(window.settings_index)
    window.format_choice.single_combo.setCurrentText('16QAM')
    window.rate_input.single_spin.setValue(400)
    window.duration.setValue(.08)
    window.carrier.setValue(915.25)
    window.sps.setValue(8)
    window.alpha.setValue(.35)
    window.filter_span.setValue(6)
    window.pn_order.setValue(15)
    window.tx_peak.setValue(.32)
    window.settle.setValue(0)
    window.switch_page(window.dashboard_index)
    window.simulation_button.click()
    wait_for_simulation(app,window)
    assert not window.messages and window.plan is None
    record=window.result_rows[0]
    folder=Path(record['folder'])
    receipt=json.loads((folder/'receipt.json').read_bytes())
    task=receipt['task']
    assert task==window.last_task==record['task']
    assert task['sps']==8 and task['alpha']==.35 and task['filter_span']==6
    assert task['pn_order']==15 and task['tx_peak']==.32 and task['carrier']==915250000
    assert task['modulation']=='16QAM' and task['duration']==.08 and task['rate']==400000
    values=np.load(folder/receipt['metadata']['baseband_filename'],allow_pickle=False)
    assert values.shape==(32000,) and np.isfinite(values).all()
    assert values.real.std()>.01 and values.imag.std()>.01
    # Independent full-period reference, using explicit settings (not the receipt).
    period=continuous_pn_waveform('16QAM',400000,sps=8,span=6,alpha=.35,pn_order=15).y
    taps=root_raised_cosine_taps(8,6,.35)
    scale=.32/max(np.sum(abs(taps[i::8])) for i in range(8))
    expected=period[1024:1024+len(values)]*scale*.35*np.exp(1j*(.25+2*np.pi*3*np.arange(len(values))/400000))
    assert np.sqrt(np.mean(abs(values-expected)**2))<.0032
    window.open_result(0,0)
    assert window.last_task==task and window.signal_views.last_recovery.locked
    panel=window.exports['npy']
    panel['directory'].setText(str(tmp_path/'out'))
    panel['action'].click()
    deadline=time.monotonic()+5
    while window.busy and time.monotonic()<deadline:
        app.processEvents()
        time.sleep(.01)
    assert not window.busy and window.export_notice.windowTitle()=='导出成功'
    np.testing.assert_array_equal(np.load(tmp_path/'out'/'original_iq.npy',allow_pickle=False),values)


def test_simulation_repeats_imported_distances_with_current_settings(app,window):
    gains={'1.5':{'tx':7,'rx':2},'5':{'tx':12,'rx':5}}
    window._load_import(Plan(rates=[20000],modulations=['BPSK'],distances=[1.5,5],gains=gains,
                             sps=12,alpha=.4,filter_span=8,pn_order=14,carrier=910e6,
                             tx_peak=.45,duration=.1,repetitions=2,settle_seconds=.05))
    window.alpha.setValue(.25)
    window.apply_button.click()
    before=window.plan.tasks()
    start=time.monotonic()
    window.simulation_button.click()
    assert window.stat_values[0].text()=='4'
    wait_for_simulation(app,window)
    assert time.monotonic()-start >= 4*(.1+.05)
    assert not window.messages and window.plan.tasks()==before
    assert len(window.result_rows)==4
    assert len({r['folder'] for r in window.result_rows})==4
    for row,prior in zip(window.result_rows,before):
        task=row['task']
        for field in ('distance','gains','rate','carrier','sps','filter_span','pn_order','tx_peak',
                      'duration','repetition','settle_seconds'):
            assert task[field]==prior[field]
        assert task['alpha']==.25
        array=np.load(Path(row['folder'])/row['metadata']['baseband_filename'])
        assert array.shape==(2000,) and np.isfinite(array).all() and np.any(array)
    assert window.result_table.currentRow()==3 and '4 条' in window.preview_source.text()


def test_simulation_rejects_invalid_filter_and_stops_during_settling(app,window,tmp_path):
    window.filter_span.setValue(5)
    window.simulation_button.click()
    assert window.simulation is None and '偶数' in window.messages[-1]
    window.filter_span.setValue(6)
    window.settle.setValue(60)
    window.simulation_button.click()
    window.stop_button.click()
    wait_for_simulation(app,window,timeout=3)
    assert not window.result_rows and not list(tmp_path.rglob('*.npy'))


def check_simulation_queue(app,window,monkeypatch):
    def unexpected_prompt(*args):
        pytest.fail('执行任务表时不应另选调制或采样率')
    monkeypatch.setattr(QtWidgets.QInputDialog,'getItem',unexpected_prompt)
    tasks=window.plan.tasks()
    window.switch_page(window.dashboard_index)
    window.simulation_button.click()
    wait_for_simulation(app,window,timeout=20)
    assert not window.messages and window.plan.tasks()==tasks
    assert [r['task'] for r in window.result_rows]==tasks
    assert len({r['folder'] for r in window.result_rows})==len(tasks)
    assert window.progress_text.text()==f'{len(tasks)} / {len(tasks)}'
    assert window.total_progress.value()==1000
    for i,(task,row) in enumerate(zip(tasks,window.result_rows)):
        folder=Path(row['folder'])
        receipt=json.loads((folder/'receipt.json').read_bytes())
        assert receipt['task']==task
        data=np.load(folder/receipt['metadata']['baseband_filename'],allow_pickle=False)
        assert data.size==round(task['rate']*task['duration']) and np.isfinite(data).all() and np.any(data)
        assert window.task_table.item(i,6).text()=='模拟完成'
        assert window.task_table.item(i,7).text()=='100%'
    assert window.last_task==tasks[-1]


def test_simulation_combines_compatible_import_fields_only(app,window,monkeypatch,tmp_path):
    groups=[Plan(name=mod,rates=[400000],modulations=[mod],distances=[1],
                 gains={'1':{'tx':12,'rx':5}},duration=.05,repetitions=1,settle_seconds=0)
            for mod in ['QPSK','8PSK']]
    queue=gui.PlanQueue(groups)
    path=tmp_path/'self_1.json'
    path.write_text(json.dumps(queue.to_dict()))
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(path),'JSON'))
    window.switch_page(window.settings_index)
    window.scan_mode_button.click()
    window.import_button.click()
    assert window.format_choice.values()==['QPSK','8PSK'] and not hasattr(window,'group_picker')
    window.apply_button.click()
    assert window.plan.tasks()==queue.tasks()
    check_simulation_queue(app,window,monkeypatch)
    window.switch_page(window.settings_index)
    click_task_cell(app,window,0)
    assert window.format_choice.values()==['8PSK'] and window.task_table.rowCount()==1


def test_saved_and_exported_npy_preview_uses_exact_record(app,window,tmp_path):
    window._load_import(gui.PlanQueue([
        Plan(rates=[rate],modulations=[mod],distances=[1],duration=.1,repetitions=1,settle_seconds=0)
        for mod,rate in [('QPSK',400000),('8PSK',1000000)]]))
    window.simulation_button.click()
    wait_for_simulation(app,window)
    assert len(window.result_rows)==2
    panel=window.exports['npy']
    for i,row in enumerate(window.result_rows):
        def check(path):
            app.processEvents()
            assert window.pages.currentIndex()==window.dashboard_index
            assert window.task_table.currentRow()==i
            assert window.last_task==row['task'] and window.last_rate==row['task']['rate']
            views=window.signal_views
            assert all(plot.isVisible() for plot in views.plots)
            data=np.load(path,allow_pickle=False)[:32768]
            np.testing.assert_array_equal(window.last_data,data)
            detail=data[-8192:][:400]
            np.testing.assert_array_equal(views.i_curve.getData()[1],detail.real)
            np.testing.assert_array_equal(views.q_curve.getData()[1],detail.imag)
            assert views.last_recovery.locked and len(views.scatter.data)>1000
            x,y=views.scatter.getData()
            np.testing.assert_allclose(x+1j*y,views.last_recovery.symbols[-2048:])
            freq,power=views.spectrum.getData()
            assert freq[0]==-row['task']['rate']/2000
            h=np.hanning(4096)
            spectrum=np.fft.fftshift(np.fft.fft(data[-8192:][:4096]*h))/h.sum()
            np.testing.assert_allclose(power,20*np.log10(np.maximum(abs(spectrum),1e-7)),atol=1e-5)
        window.reset_signal_views()
        window.switch_page(window.data_index)
        window.result_table.cellDoubleClicked.emit(i,1)
        check(Path(row['folder'])/row['metadata']['baseband_filename'])
        window.switch_page(window.data_index)
        out=tmp_path/f'export{i}'
        panel['directory'].setText(str(out))
        panel['digits'].setCurrentIndex(panel['digits'].findData(5))
        panel['action'].click()
        deadline=time.monotonic()+5
        while window.busy and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.01)
        window.reset_signal_views()
        window.select_record(1-i,0)
        next(b for b in window.export_notice.findChildren(QtWidgets.QPushButton) if b.text()=='预览信号').click()
        check(next(out.glob('*.npy')))
    assert not window.messages


def test_simulation_runs_all_imported_conditions_except_removed_row(app,window,monkeypatch):
    window.switch_page(window.settings_index)
    window._load_import(Plan(rates=[20000,1000000],modulations=['8PSK','16QAM'],distances=[1,5],
                             duration=.05,repetitions=2,settle_seconds=0))
    click_task_cell(app,window,4)
    assert window.task_table.rowCount()==15
    check_simulation_queue(app,window,monkeypatch)


def test_simulation_runs_manual_duplicates_and_ignores_unqueued_draft(app,window,monkeypatch):
    window.duration.setValue(.06)
    window.settle.setValue(0)
    window.apply_button.click()
    window.apply_button.click()
    window.duration.setValue(.09)
    window.format_choice.single_combo.setCurrentText('16QAM')
    window.rate_input.single_spin.setValue(1000)
    window.alpha.setValue(.4)
    window.apply_button.click()
    window.format_choice.single_combo.setCurrentText('BPSK')
    window.duration.setValue(60)
    assert [t['modulation'] for t in window.plan.tasks()]==['QPSK','QPSK','16QAM']
    check_simulation_queue(app,window,monkeypatch)


def test_simulation_imported_selection_does_not_limit_queue(app,window,monkeypatch):
    window.switch_page(window.settings_index)
    queue=gui.PlanQueue([Plan(rates=[rate],modulations=[mod],distances=[1],
                              duration=.05,repetitions=1,settle_seconds=0)
                         for rate,mod in [(400000,'QPSK'),(20000,'BPSK'),(400000,'QPSK')]])
    window._load_import(queue)
    click_task_cell(app,window,1,1)
    assert window.format_choice.values()==['BPSK'] and window.rate_input.values()==[20000]
    assert window.plan.tasks()==queue.tasks()
    check_simulation_queue(app,window,monkeypatch)


def test_simulation_keeps_existing_plan_and_results_and_handles_stop(app,window,tmp_path,monkeypatch):
    window.duration.setValue(.2)
    window.format_choice.single_combo.setCurrentText('16QAM')
    window.apply_plan()
    tasks=window.plan.tasks()
    window.total_progress.setValue(275)
    window.task_table.item(0,6).setText('已保存')
    window.progress_text.setText('1 / 3')
    from usrp_studio.coordinator import SimulationRadio
    real_receive=SimulationRadio.receive
    def fast(self,*args):
        self.speed=100
        return real_receive(self,*args)
    monkeypatch.setattr(SimulationRadio,'receive',fast)
    for i in range(2):
        window.simulation_button.click()
        wait_for_simulation(app,window)
        assert len(window.result_rows)==i+1 and window.result_table.currentRow()==i
        assert window.result_table.item(i,0).text()==f'模拟 {i+1}'
    files=[Path(r['folder'])/r['metadata']['baseband_filename'] for r in window.result_rows]
    assert files[0]!=files[1] and not np.array_equal(np.load(files[0]),np.load(files[1]))
    monkeypatch.setattr(SimulationRadio,'receive',real_receive)
    window.simulation_button.click()
    window.stop_button.click()
    wait_for_simulation(app,window)
    assert window.preview_source.text()=='模拟采集已停止'
    assert window.plan.tasks()==tasks and window.start_button.isEnabled()
    assert window.total_progress.value()==275 and window.progress_text.text()=='1 / 3'
    assert window.task_table.item(0,6).text()=='已保存'
    assert window.result_table.rowCount()==2 and window.result_table.currentRow()==1
    assert not window.messages
    window.output_dir.setText(str(files[0]))
    window.simulation_button.click()
    wait_for_simulation(app,window)
    assert '模拟采集失败' in window.messages[-1] and len(window.result_rows)==2
    assert window.simulation_button.isEnabled() and window.monitor_button.isEnabled()
    window.output_dir.setText(str(tmp_path/'captures'))
    window.messages.clear()
    configure_small_plan(window)
    window.apply_plan()
    window.start_plan()
    try:
        assert not window.simulation_button.isEnabled()
        assert [Path(r['folder']) for r in window.result_rows]==[p.parent for p in files]
    finally:
        window.stop_plan()
        wait_for_plan(app,window)
    assert window.simulation_button.isEnabled() and not window.messages


def test_independent_monitor_streams_without_plan_files_and_blocks_plan(app,window,tmp_path):
    window.rate_input.single_spin.setValue(500)
    window.format_choice.single_combo.setCurrentIndex(window.format_choice.single_combo.findData('256QAM'))
    window.distance_editor.rows[0]['distance'].setValue(2.5)
    window.distance_editor.rows[0]['rx'].setValue(5)
    window.apply_plan()
    window.toggle_monitor()
    assert window.monitor.task['rate']==500000
    assert window.monitor.task['modulation']=='256QAM'
    assert window.monitor.task['distance']==2.5 and window.monitor.task['gains']['rx']==5
    monitor=window.monitor
    try:
        deadline=time.monotonic()+4
        while time.monotonic()<deadline and window.receive_frame_count<2:
            app.processEvents();time.sleep(.01)
        assert window.receive_frame_count>=2
        assert '仿真监听' in window.preview_source.text()
        assert not window.start_button.isEnabled() and not window.pages.widget(window.settings_index).isEnabled()
        assert not window.pages.widget(window.devices_index).isEnabled()
        assert window.monitor_button.isEnabled() and not window.simulation_button.isEnabled()
        assert window.monitor_button.toolTip()=='停止监听'
        window.start_plan()
        assert window.controller is None
        assert not list(tmp_path.rglob('*.npy')) and not list(tmp_path.rglob('receipt.json'))
    finally:
        window.toggle_monitor()
        deadline=time.monotonic()+4
        while time.monotonic()<deadline and window.monitor is not None:
            app.processEvents();time.sleep(.01)
    assert window.monitor is None and monitor.closed and not monitor.thread.is_alive()
    assert window.start_button.isEnabled() and window.monitor_button.toolTip()=='预览接收'
    assert '最后一帧已冻结' in window.preview_source.text()


def test_only_locked_symbols_display_and_loss_of_lock_clears_stale_points(app,window):
    from test_recovery import channel_fixture
    task,data,cfo=channel_fixture('QPSK',400000)
    window.signal_views.update_data(data,400000,task)
    assert window.signal_views.last_recovery.locked
    assert window.signal_views.constellation_title.text() == '星座图'
    assert not window.signal_views.plots[1].toolTip()
    recovered=window.signal_views.last_recovery
    np.testing.assert_array_equal(window.signal_views.scatter.data['x'],recovered.symbols[-2048:].real)
    np.testing.assert_array_equal(window.signal_views.scatter.data['y'],recovered.symbols[-2048:].imag)
    np.testing.assert_array_equal(window.signal_views.i_curve.getData()[1],data[-8192:][:400].real)
    window_fn=np.hanning(4096)
    fft=np.fft.fftshift(np.fft.fft(data[-8192:-4096]*window_fn))/window_fn.sum()
    np.testing.assert_allclose(window.signal_views.spectrum.getData()[1],20*np.log10(np.maximum(abs(fft),1e-7)))
    assert not window.signal_views.findChildren(QtWidgets.QComboBox)
    window.signal_views.update_data(np.zeros_like(data),400000,task)
    assert window.signal_views.constellation_title.text() == '星座图'
    assert not len(window.signal_views.scatter.data)
    assert not window.signal_views.plots[1].toolTip()
    assert window.signal_views.i_curve.getData()[1] is not None
    assert window.signal_views.spectrum.getData()[1] is not None


def test_user_gain_settings_persist_and_standard_plan_keeps_calibration(app,window):
    for controls in window.distance_editor.rows:controls['tx'].setValue(12);controls['rx'].setValue(5)
    window.save_profile()
    window.restore_standard()
    assert window.plan.gains['1']=={'tx':12,'rx':5}
    other=gui.MainWindow()
    try:
        assert all(r['tx'].value()==12 and r['rx'].value()==5 for r in other.distance_editor.rows)
    finally:other.close()


def test_single_pc_normal_start_sweeps_without_manual_worker(app,window):
    configure_small_plan(window,all_formats=True)
    assert window.topology.currentData()=='single_pc'
    window.tx_host.setText('unreachable.invalid')
    window.token.setText('')  # Local control generates its own private key.
    live_tx=[]
    servers=[]
    def observe(event):
        if event['kind']=='state' and event['state']=='distance':window.pause_resume()
        if event['kind']=='state' and event['state']=='capturing':
            server=window.local_run_server
            servers.append(server)
            live_tx.append(server.worker.status()['state'])
            assert server.httpd.server_address[0]=='127.0.0.1'
    window.bridge.event.connect(observe)
    window.start_plan()
    wait_for_plan(app,window)
    assert window.controller.state=='completed'
    assert window.completed_count==18
    assert live_tx==['transmitting']*18
    assert window.local_run_server is None
    assert all(not server.thread.is_alive() and server.worker._stop_confirmed() for server in servers)
    assert window.result_table.rowCount()==18 and not window.messages


def test_single_pc_stop_closes_both_roles(app,window):
    configure_small_plan(window,duration=2)
    services=[]
    def observe(event):
        if event['kind']=='state' and event['state']=='distance':window.pause_resume()
        if event['kind']=='state' and event['state']=='capturing':
            services.append(window.local_run_server)
            window.stop_plan()
    window.bridge.event.connect(observe)
    window.start_plan()
    wait_for_plan(app,window)
    assert window.controller.state=='stopped'
    assert window.completed_count==0
    assert services and services[0].worker._stop_confirmed()
    assert not services[0].thread.is_alive()
    assert window.local_run_server is None and not window.messages


def test_single_pc_rejects_same_hardware_device_before_start(app,window):
    window.backend.setCurrentIndex(window.backend.findData('ni'))
    window.rx_device.setText('192.168.10.2')
    window.tx_device.setText('192.168.10.2')
    window.apply_plan()
    window.start_plan()
    assert window.controller is None and window.local_run_server is None
    assert any('两个不同的设备地址' in message for message in window.messages)


def test_single_pc_failed_launch_cleans_up_service(app,window,monkeypatch):
    configure_small_plan(window)
    services=[]
    def fail(client,settings):
        services.append(window.local_run_server)
        raise RuntimeError('injected controller startup failure')
    monkeypatch.setattr(window,'_start_controller',fail)
    window.start_plan()
    assert window.local_run_server is None
    assert services and not services[0].thread.is_alive()
    assert services[0].worker._stop_confirmed()
    assert window.messages==['injected controller startup failure']


def test_two_pc_selection_preserves_manual_control_and_profile(app,window,tmp_path):
    window.topology.setCurrentIndex(window.topology.findData('two_pc'))
    assert window.tx_host.isEnabled() and window.worker_button.isEnabled()
    window.tx_host.setText('192.168.50.7')
    window.save_profile()
    window.topology.setCurrentIndex(window.topology.findData('single_pc'))
    window._load_profile()
    assert window.topology.currentData()=='two_pc'
    assert window.tx_host.text()=='192.168.50.7'
    assert window.profile_values()['topology']=='two_pc'
    assert not window.messages


def test_portable_profile_after_moving_folder(window,tmp_path,monkeypatch):
    import shutil
    window.output_dir.setText(str(tmp_path/'captures'))
    window.save_profile()
    profile=tmp_path/'connection_profile.json'
    saved=json.loads(profile.read_bytes())
    assert saved['output_dir']=='captures'
    other=tmp_path/'换一台电脑'/'USRP Studio'
    other.mkdir(parents=True)
    shutil.copyfile(profile,other/profile.name)
    monkeypatch.setattr(gui,'app_folder',lambda:other)
    monkeypatch.chdir(tmp_path.parent)
    window._load_profile()
    assert Path(window.profile_values()['output_dir'])==other/'captures'
    window.output_dir.setText(str(tmp_path/'outside'))
    window.save_profile()
    window._load_profile()
    assert Path(window.output_dir.text())==tmp_path/'outside'


def test_legacy_remote_profile_keeps_two_pc_workflow(app,window,tmp_path):
    (tmp_path/'connection_profile.json').write_text(json.dumps({'tx_host':'192.168.50.8'}),encoding='utf-8')
    window._load_profile()
    assert window.topology.currentData()=='two_pc'
    assert window.worker_button.isEnabled() and not window.messages


def test_local_simulation_refresh_and_navigation(app,window,tmp_path,monkeypatch):
    # Simulated IQ needs carrier/timing recovery. Existing Recovered slices do not.
    bar=window.segments
    bar.root=tmp_path
    samples=np.arange(1024,dtype=np.complex64)*.001j
    np.save(tmp_path/'test.npy',samples)
    rec=dict(split='test',mod='BPSK',tx='T3',file='test.npy',count=1,repeat=9,stamp='test')
    (tmp_path/'manifest.json').write_text(json.dumps(dict(
        length=1024,rate=400000,kind='recovered',records=[rec])))
    window.switch_page(window.dashboard_index)
    window.local_button.click()
    assert bar.split.currentData()=='test'
    window.rate_input.single_spin.setValue(20)
    window.duration.setValue(.96)
    window.sps.setValue(8)
    window.alpha.setValue(.35)
    window.filter_span.setValue(6)
    window.settle.setValue(0)
    window.simulation_button.click()
    wait_for_simulation(app,window)
    event=window.result_rows[-1]
    path=Path(event['folder'])/event['metadata']['baseband_filename']
    raw=np.load(path)
    window.local_button.click()
    assert bar.split.findData('simulation')==-1 and not hasattr(bar,'open_npy')
    def choose(parent,title,folder,pattern):
        assert Path(folder)==tmp_path/'captures' and '*.npy' in pattern
        return str(path),''
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',choose)
    bar.browse.click()
    assert all(box.isHidden() for box in (bar.split,bar.mod,bar.tx))
    assert window.last_task['modulation']=='QPSK'
    assert bar.path==path and len(raw)==19200 and bar.index.maximum()==18 and bar.index.value()==1
    assert window.last_rate==20000 and '51.2 ms' in bar.index.toolTip()
    assert window.last_task['alpha']==.35 and window.last_task['sps']==8 and window.last_task['filter_span']==6
    bar.next.click()
    np.testing.assert_array_equal(window.last_data,raw[1024:2048])
    bar.index.setValue(18)
    v=window.signal_views
    assert v.last_recovery.locked and len(v.scatter.data)>1500
    np.testing.assert_array_equal(bar.constellation_window.samples,raw[2*1024:18*1024])
    np.testing.assert_array_equal(v.i_curve.getData()[1],raw[17*1024:18*1024].real)
    assert v.spectrum.getData()[0][0]==-10 and len(v.spectrum.getData()[1])==1024
    dest=tmp_path/'one.npy'
    monkeypatch.setattr(QtWidgets.QFileDialog,'getSaveFileName',lambda *args:(str(dest),''))
    bar.export.click()
    np.testing.assert_array_equal(np.load(dest),raw[17*1024:18*1024])
    window.local_button.click()
    window.local_button.click()
    assert bar.split.currentText()=='测试集' and not bar.tx.isHidden()
    np.testing.assert_array_equal(window.last_data,samples)
    assert v.last_recovery is None
    window.open_inference()
    assert window.inference_page.root==tmp_path and len(window.inference_page.records)==1


def test_local_simulation_reopen_after_restart_and_export(app,window,tmp_path,monkeypatch):
    from usrp_studio.segments import simulation_records
    from usrp_studio.data_tools import export_iq
    window._load_import(gui.PlanQueue([
        Plan(rates=[rate],modulations=[mod],distances=[1],duration=.06,repetitions=1,settle_seconds=0)
        for rate,mod in [(400000,'QPSK'),(1000000,'8PSK'),(400000,'QPSK')]]))
    window.simulation_button.click()
    wait_for_simulation(app,window)
    root=tmp_path/'captures'/'SIMULATION'
    for name,body in [('bad','{'),('interrupted','{"status":"failed"}')]:
        (root/name).mkdir()
        (root/name/'receipt.json').write_text(body)
    assert len(simulation_records(root))==3
    event=window.result_rows[1]
    original=Path(event['folder'])/event['metadata']['baseband_filename']
    exported=Path(export_iq(original,tmp_path/'exports','npy')['output'])
    second=gui.MainWindow()
    try:
        second.backend.setCurrentIndex(0)
        bar=second.segments
        bar.root=tmp_path/'missing'
        second.local_button.click()
        assert bar.split.findData('simulation')==-1 and bar.tx.isHidden()
        latest=Path(window.result_rows[-1]['folder'])/window.result_rows[-1]['metadata']['baseband_filename']
        monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(latest),''))
        bar.browse.click()
        assert bar.path==latest and bar.index.maximum()==23
        bar.index.setValue(23)
        np.testing.assert_array_equal(bar.constellation_window.samples,np.load(latest)[7*1024:23*1024])
        assert not bar.next.isEnabled()
        monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:('',''))
        bar.browse.click()
        assert bar.path==latest and bar.index.value()==23
        monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(exported),''))
        bar.browse.click()
        assert bar.path==exported and bar.index.maximum()==58 and bar.index.value()==1
        assert second.last_rate==1000000 and second.last_task['modulation']=='8PSK'
        assert second.signal_views.last_recovery.locked
        np.testing.assert_array_equal(second.last_data,np.load(exported)[:1024])
        errors=[]
        monkeypatch.setattr(QtWidgets.QMessageBox,'warning',lambda *args:errors.append(args[-1]))
        invalid=tmp_path/'other.npy'
        np.save(invalid,np.zeros(60000,dtype=np.complex64))
        monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(invalid),''))
        bar.browse.click()
        assert errors and bar.path==exported
        monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',lambda *args:(str(original),''))
        bar.browse.click()
        assert bar.path==original and bar.mod.isHidden() and bar.tx.isHidden()
    finally:
        second.close()


def test_local_segment_navigation_and_return_to_live(app, window, tmp_path, monkeypatch):
    window.clear_plan()
    z = np.arange(2048).reshape(2,1024).astype(np.complex64) * (.001+.002j)
    np.save(tmp_path/"shard.npy", z)
    rows = [dict(split=split, mod=mod, tx="T4", file="shard.npy", count=2,
                 repeat=9, stamp="2026-10-31_01-23-45") for split in ["test","val"] for mod in ["BPSK","16QAM"]]
    doc = dict(length=1024, rate=400000, kind="recovered", records=rows)
    (tmp_path/"manifest.json").write_text(json.dumps(doc))
    bar=window.segments
    bar.root=tmp_path
    app.processEvents()
    before=window.signal_views.geometry()
    window.local_button.click()
    for _ in range(3):app.processEvents()
    assert window.pages.currentIndex()==window.dashboard_index and bar.isVisible()
    assert all(w.isVisible() for w in (window.start_button, window.monitor_button,
                                       window.log_view, window.task_table, *window.stat_values))
    assert window.signal_views.geometry()==before
    assert not window.inference_page.isVisible() and window.inference_page.path is None
    assert window.plan is None and not window.signal_views.findChildren(QtWidgets.QComboBox)
    np.testing.assert_array_equal(window.last_data, z[0])
    bar.next.click()
    assert not bar.next.isEnabled()
    np.testing.assert_array_equal(window.signal_views.i_curve.getData()[1], z[1].real)
    np.testing.assert_array_equal(window.signal_views.scatter.data["x"],z.ravel()[::16].real)
    dest=tmp_path/"one.npy"
    monkeypatch.setattr(QtWidgets.QFileDialog,"getSaveFileName",lambda *a:(str(dest),""))
    bar.export.click()
    np.testing.assert_array_equal(np.load(dest),z[1])
    assert not any(b.text()=="推理" for b in window.pages.widget(window.dashboard_index).findChildren(QtWidgets.QPushButton))
    bar.mod.setCurrentIndex(1)
    assert bar.index.value()==1 and window.last_task["modulation"]=="16QAM"
    bar.split.setCurrentIndex(1)
    assert bar.current_row["split"]=="val"
    window.reset_signal_views()
    assert not window.local_button.isChecked()
    assert window.signal_views.constellation_title.text()=="星座图"
    assert not window.messages


def test_browser_skip_is_per_recording_and_does_not_change_library(window, tmp_path):
    from usrp_studio.export_test_slices import export
    from usrp_studio.segments import library, browser_records
    rows = []
    arrays = []
    for repeat, count in [(9, 86), (10, 70)]:
        samples = np.full((count, 1024), 1j * repeat, dtype=np.complex64)
        samples.real[:] = np.arange(count)[:, None]
        arrays.append(samples)
        name = f"{repeat}.npy"
        np.save(tmp_path / name, samples)
        rows.append(dict(tx="T6", mod="BPSK", split="test", repeat=repeat, stamp="00",
                         file=name, count=count))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(length=1024, rate=400000, kind="recovered", records=rows)))
    before = manifest.read_bytes()
    export(tmp_path, skip=64)
    assert library(tmp_path) == rows and manifest.read_bytes() == before
    assert [r["count"] for r in browser_records(tmp_path)] == [22, 6]
    window.segments.root = tmp_path
    window.local_button.click()
    window.open_inference()
    page = window.inference_page
    for task in ("调制识别", "辐射源识别"):
        page.task.setCurrentText(task)
        assert page.index.value() == 1
        for bar in (window.segments, page):
            assert bar.index.maximum() == 28
            for number, rec, offset in [(1, 0, 64), (22, 0, 85), (23, 1, 64), (28, 1, 69)]:
                bar.index.setValue(number)
                np.testing.assert_array_equal(bar.data, arrays[rec][offset])
                assert bar.constellation_window.first >= 64
                assert bar.constellation_window.count == (6 if rec else 16)
                assert bar.constellation_window.samples.real.min() >= 64
    for row, array in zip(rows, arrays):
        np.testing.assert_array_equal(np.load(tmp_path / row["file"]), array)


def test_local_segments_across_recordings_on_both_pages(app, window, tmp_path, monkeypatch):
    records = []
    for repeat, count in [(10, 3), (9, 2)]:
        name = f"{repeat}.npy"
        samples = np.arange(count * 1024).reshape(count, 1024) * .0001 + repeat * 1j
        np.save(tmp_path / name, samples.astype(np.complex64))
        records.append(dict(split="test", mod="BPSK", tx="T9", file=name, count=count,
                            repeat=repeat, stamp="2026-10-31_08-42-34"))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(
        length=1024, rate=400000, kind="recovered", records=records)))
    window.segments.root = tmp_path
    window.local_button.click()
    for page in (window, window.inference_page):
        if page is not window:
            window.open_inference()
            page.task.setCurrentText("辐射源识别")
        bar = window.segments if page is window else page
        expected = ["数据集", "调制方式", "辐射源"] if page is window else ["识别任务"]
        assert [c.accessibleName() for c in bar.findChildren(QtWidgets.QComboBox)] == expected
        assert bar.index.maximum() == 5 and bar.index.value() == 1
        total = bar.total if page is window else page.count
        assert total.text() == "/ 5" and not bar.prev.isEnabled()
        bar.index.setValue(2)
        assert bar.path.name == "9.npy" and bar.index.value() == 2
        if page is not window:
            page.run.click()
            assert page.result.text() != "—"
        bar.next.click()
        second = np.load(tmp_path / "10.npy")
        assert bar.path.name == "10.npy" and bar.index.value() == 3
        np.testing.assert_array_equal(bar.constellation_window.samples, second.ravel())
        if page is window:
            np.testing.assert_array_equal(window.last_data, second[0])
            assert "偏移 0.00000 s" in bar.index.toolTip()
            dest = tmp_path / "export.npy"
            monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a: (str(dest), ""))
            bar.export.click()
            np.testing.assert_array_equal(np.load(dest), second[0])
        else:
            np.testing.assert_array_equal(page.data, second[0])
            assert page.result.text() == "—" and not len(page.signal_views.scatter.data)
        bar.prev.click()
        assert bar.path.name == "9.npy" and bar.index.value() == 2
        bar.index.setValue(5)
        assert not bar.next.isEnabled()
        np.testing.assert_array_equal(bar.data, second[-1])


def test_local_toggle_preserves_each_viewbox_width(app,window,tmp_path):
    z=np.exp(.012j*np.arange(1024))
    np.save(tmp_path/"blocks.npy",np.stack([z*.0007, z*.03]))
    record=dict(split="test",mod="BPSK",tx="T3",file="blocks.npy",count=2,
                repeat=9,stamp="2026-10-31_08-42-23")
    doc=dict(length=1024,rate=400000,kind="recovered",records=[record])
    (tmp_path/"manifest.json").write_text(json.dumps(doc))
    window.segments.root=tmp_path

    def widths():
        for _ in range(5):app.processEvents()
        sizes=[(p.parentWidget().size().toTuple(),p.getViewBox().size().toTuple())
               for p in window.signal_views.plots]
        assert sizes[0] == sizes[1] == sizes[2]
        return sizes

    for size in [(1480,959),(1080,700)]:
        window.resize(*size)
        before=widths()
        window.local_button.click()
        window.segments.index.setValue(1)
        assert widths()==before
        window.segments.next.click()
        assert widths()==before
        window.local_button.click()
        assert widths()==before


def test_inline_empty_library_and_plot_proportions(app,window,tmp_path,monkeypatch):
    window.segments.root = tmp_path
    monkeypatch.setattr(QtWidgets.QFileDialog,"getExistingDirectory",lambda *a:pytest.fail("unexpected folder dialog"))
    window.local_button.click()
    assert window.segments.isVisible() and not window.segments.export.isEnabled()
    window.local_button.click()
    assert not window.segments.isVisible()
    for width, height in [(1080,700),(1480,959),(1707,1019),(1707,1067)]:
        window.resize(width,height)
        for _ in range(5):app.processEvents()
        left,center,right=[p.getViewBox().size() for p in window.signal_views.plots]
        assert left == center == right
        assert window.signal_views.plots[1].getViewBox().state['aspectLocked'] == 1


def test_maximized_and_restored_plot_sizes(app,window):
    for show in (window.showMaximized, window.showNormal):
        show()
        for _ in range(5):app.processEvents()
        assert not window.isFullScreen()
        sizes=[p.getViewBox().size() for p in window.signal_views.plots]
        assert sizes[0] == sizes[1] == sizes[2]


def test_inference_segment_number_uses_horizontal_buttons_and_typing(app,window,tmp_path):
    from PySide6.QtTest import QTest
    path=tmp_path/'signal.npy'
    np.save(path,np.ones(3072,dtype=np.complex64))
    window.open_inference(path)
    page=window.inference_page
    app.processEvents()
    assert page.index.buttonSymbols()==QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons
    assert page.prev.isVisible() and page.next.isVisible()
    page.index.setFocus()
    page.index.selectAll()
    QTest.keyClicks(page.index,'1')
    QTest.keyClick(page.index,QtCore.Qt.Key.Key_Return)
    assert page.index.value()==1 and not page.prev.isEnabled()
    page.next.click()
    assert page.index.value()==2
    page.prev.click()
    assert page.index.value()==1


def test_local_only_page_and_explicit_cli_file(app,window,tmp_path):
    window.navigation[-1].click()
    page=window.inference_page
    app.processEvents()
    assert window.pages.currentWidget().widget() is page
    assert page.isVisible() and not page.isWindow() and window.page_title.text()=="信号识别"
    assert sum(b.isChecked() for b in window.navigation)==1
    p=tmp_path/"unlabelled.npy"
    data=np.exp(.01j*np.arange(2048)).astype(np.complex64)
    np.save(p,data)
    assert not page.acceptDrops()
    assert page.findChildren(QtWidgets.QComboBox) == [page.task]
    window.open_inference(p)
    assert page.path == p
    views=page.signal_views
    assert all(w.isVisible() for w in (views,page.confidence_panel,page.summary))
    assert views.i_curve.getData()[1] is None and views.spectrum.getData()[1] is None
    page.run.click()
    assert all(w.isVisible() for w in (views,page.confidence_panel,page.summary))
    np.testing.assert_array_equal(views.i_curve.getData()[1],data[:1024].real)
    assert len(views.spectrum.getData()[1])==1024 and len(views.scatter.data)==128
    assert page.result.text()!="—" and page.score.text().endswith("%")
    page.next.click()
    assert page.index.value()==2 and page.result.text()=="—"
    assert views.q_curve.getData()[1] is None and views.isVisible()
    page.task.setCurrentIndex(1)
    page.run.click()
    np.testing.assert_array_equal(views.q_curve.getData()[1],data[1024:].imag)
    assert page.result.text().startswith("T")
    np.save(p,np.ones(1023))
    page.load(p)
    assert not page.run.isEnabled() and page.result.text()=="—" and page.detail.text()
    assert views.i_curve.getData()[1] is None and not len(views.scatter.data)


def test_inference_uses_single_raw_block_and_own_synced_plots(app,window,tmp_path,monkeypatch):
    from test_recovery import channel_fixture
    from usrp_studio import segment_ui
    task,data,_=channel_fixture("BPSK",400000)
    z=data.astype(np.complex64).reshape(-1,1024)
    p=tmp_path/"QPSK_T4.npy"
    np.save(p,z)
    seen=[]
    def predict(raw,task,folder):
        seen.append((task,raw.copy()))
        return [(name,float(i==0)) for i,name in enumerate(segment_ui.LABELS[task])]
    monkeypatch.setattr(segment_ui,"predict",predict)
    window.signal_views.update_data(data,400000,task)
    before=window.signal_views.scatter.data['x'].copy()
    window.open_inference(p,16)
    page=window.inference_page
    assert not seen
    page.run.click()
    assert seen[0][0]=="modulation" and page.result.text()=="BPSK"
    np.testing.assert_array_equal(seen[0][1],z[15])
    assert len(page.signal_views.scatter.data)==1024
    assert page.rows[0][1].value()==10000
    assert page.score.text()==page.rows[0][2].text()==">99.99%"
    assert page.rows[1][2].text()=="<0.01%"
    for _ in range(5):app.processEvents()
    sizes=[plot.getViewBox().size() for plot in page.signal_views.plots]
    assert sizes[0]==sizes[1]==sizes[2]
    window.navigation[window.dashboard_index].click()
    np.testing.assert_array_equal(before,window.signal_views.scatter.data['x'])
    window.navigation[-1].click()
    assert page.result.text()=="BPSK" and page.index.value()==16
    page.task.setCurrentIndex(1)
    assert not len(page.signal_views.scatter.data) and page.rows[0][1].value()==0
    assert all(w.isVisible() for w in (page.signal_views,page.confidence_panel,page.summary))
    page.run.click()
    assert page.result.text()=="T3" and not page.detail.text()
    assert [t for t,_ in seen]==["modulation","modulation","emitter"]
    for _,raw in seen:np.testing.assert_array_equal(raw,z[15])
    np.save(p,z[15])
    page.load(p)
    page.run.click()
    assert page.constellation_window.count==1
    assert 0<len(page.signal_views.scatter.data)<=64


def test_local_recovered_symbols_follow_segment_without_changing_iq(app,window,tmp_path):
    from test_recovery import channel_fixture
    task,data,_=channel_fixture("BPSK",400000)
    blocks=data.astype(np.complex64).reshape(-1,1024)
    np.save(tmp_path/"bpsk.npy",blocks)
    row=dict(split="test",mod="BPSK",tx="T3",file="bpsk.npy",count=len(blocks),
             repeat=9,stamp="2026-10-31_08-42-23")
    doc=dict(length=1024,rate=400000,kind="recovered",records=[row])
    (tmp_path/"manifest.json").write_text(json.dumps(doc))
    window.segments.root=tmp_path
    window.local_button.click()
    views=window.signal_views
    for index in (15,16,0,31):
        window.segments.index.setValue(index+1)
        np.testing.assert_array_equal(window.last_data,blocks[index])
        np.testing.assert_array_equal(views.i_curve.getData()[1],blocks[index].real)
        assert views.last_recovery is None and views.constellation_title.text()=="星座图"
        first=min(max(0,index-8),len(blocks)-16)
        expected=blocks[first:first+16].ravel()[::16]
        assert len(expected)==1024
        assert "个符号" not in views.plots[1].toolTip()
        np.testing.assert_array_equal(views.scatter.data['x'],expected.real)
        np.testing.assert_array_equal(views.scatter.data['y'],expected.imag)
        win=np.hanning(1024)
        power=abs(np.fft.fftshift(np.fft.fft(blocks[index]*win)))/win.sum()
        np.testing.assert_allclose(views.spectrum.getData()[1],20*np.log10(np.maximum(power,1e-7)))

@pytest.mark.parametrize("value,expected",[
    (1.0,">99.99%"), (0.999999999999374,">99.99%"),
    (0.999979564638037,">99.99%"), (0.9995136,"99.95%"),
    (0.821235,"82.12%"), (0.00001356,"<0.01%"), (5e-13,"<0.01%")])
def test_confidence_display(value,expected):
    from usrp_studio.segment_ui import format_confidence
    assert format_confidence(value)==expected

def test_t5_bpsk_rotation_is_display_only(window, tmp_path, monkeypatch):
    from usrp_studio import segment_ui
    from usrp_studio.segments import ConstellationWindow
    rng = np.random.default_rng(71)
    wave = rng.choice([-1., 1.], (16, 1024)) * np.exp(.2j)
    wave += .03 * (rng.normal(size=wave.shape) + 1j*rng.normal(size=wave.shape))
    wave = wave.astype(np.complex64)
    np.save(tmp_path/"iq.npy", wave)
    row = dict(split="test", tx="T5", mod="BPSK", repeat=9, stamp="test",
               file="iq.npy", count=len(wave))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(
        length=1024, rate=400000, kind="recovered", records=[row])))
    window.segments.root = tmp_path
    window.local_button.click()
    window.segments.index.setValue(1)
    view = ConstellationWindow(wave.ravel(), 0, 16)
    for mod, tx in (("BPSK", "T6"), ("QPSK", "T5"), ("BPSK", None)):
        np.testing.assert_array_equal(view.display_symbols(mod, tx), view.symbols)
    seen = []
    def predict(data, task, folder):
        seen.append(data.copy())
        return [("T6", .8)]
    monkeypatch.setattr(segment_ui, "predict", predict)
    window.open_inference()
    page = window.inference_page
    page.task.setCurrentIndex(page.task.findData("emitter"))
    page.run.click()
    assert page.result.text() == "T6" and page.truth.text() == "T5"
    np.testing.assert_array_equal(seen, wave[:1])
    for panel in (window.signal_views, page.signal_views):
        scatter = panel.scatter.data
        pts = scatter["x"] + 1j * scatter["y"]
        assert len(pts) == 1024 and abs(np.angle(-np.mean(pts**2))) < 1e-10
        rotation = pts/view.symbols
        assert abs(rotation[0]) == pytest.approx(1.)
        np.testing.assert_allclose(rotation, rotation[0], atol=1e-10)
        np.testing.assert_array_equal(panel.i_curve.getData()[1], wave[0].real)
        np.testing.assert_array_equal(panel.q_curve.getData()[1], wave[0].imag)
    np.testing.assert_array_equal(np.load(tmp_path/"iq.npy"), wave)


def test_recovered_64qam_preview_matches_on_both_pages_even_if_prediction_wrong(window, tmp_path, monkeypatch):
    from usrp_studio import segment_ui
    samples = (.7+.7j)*np.exp(.003j*np.arange(16*1024))
    data = samples.astype(np.complex64).reshape(16, 1024)
    np.save(tmp_path/"iq.npy", data)
    row = dict(split="test", tx="T6", mod="64QAM", repeat=9, stamp="stamp",
               file="iq.npy", count=len(data))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(
        length=1024, rate=400000, kind="recovered", records=[row])))
    window.segments.root = tmp_path
    window.local_button.click()
    window.segments.index.setValue(1)
    scatter = window.signal_views.scatter.data
    points = scatter["x"] + 1j*scatter["y"]
    assert len(points) == 1024 and not np.allclose(points, samples[::16])
    np.testing.assert_allclose(abs(points), abs(samples[::16]), atol=1e-6)
    calls = []
    def predict(block, task, folder):
        calls.append(block.copy())
        return [("16QAM", .81)]
    monkeypatch.setattr(segment_ui, "predict", predict)
    window.open_inference()
    page = window.inference_page
    assert not calls and not len(page.signal_views.scatter.data)
    page.run.click()
    assert page.result.text() == "16QAM" and page.truth.text() == "64QAM"
    np.testing.assert_array_equal(calls, data[:1])
    np.testing.assert_array_equal(page.signal_views.i_curve.getData()[1], data[0].real)
    np.testing.assert_array_equal(page.signal_views.q_curve.getData()[1], data[0].imag)
    plotted = page.signal_views.scatter.data
    np.testing.assert_array_equal(plotted["x"] + 1j*plotted["y"], points)


def test_recognition_groups_holdout_only_and_independent_truth(window, tmp_path, monkeypatch):
    from usrp_studio import segment_ui
    records = []
    for i, (split, tx, mod, rx) in enumerate([
        ("test", "T10", "BPSK", "R2"), ("test", "T6", "16QAM", "R2"),
        ("val", "T6", "BPSK", "R2"), ("test", "T6", "BPSK", "R2"),
        ("test", "T3", "BPSK", "R2"), ("test", "T6", "BPSK", "R1"),
        ("train", "T6", "BPSK", "R2"), ("test", "T3", "16QAM", "R2"),
    ]):
        file = f"{i}.npy"
        np.save(tmp_path/file, np.full((2, 1024), i+1j, np.complex64))
        records.append(dict(split=split, tx=tx, mod=mod, source=f"data_{rx.lower()}_{tx.lower()}/x",
                            repeat=9, stamp="2026-10-31_08-42-23", file=file, count=2))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(
        length=1024, rate=400000, kind="recovered", records=records)))
    seen = []
    def predict(raw, task, folder):
        seen.append((task, raw.copy()))
        return [("T6" if task == "emitter" else "BPSK", .8123)]
    monkeypatch.setattr(segment_ui, "predict", predict)
    from usrp_studio.export_test_slices import export
    from usrp_studio.segments import recognition_folder
    export(tmp_path)
    window.segments.root = tmp_path
    window.open_inference()
    page = window.inference_page
    assert page.index.value() == 1 and page.path.name == "1.npy"
    assert list(page.groups) == ["BPSK", "16QAM"]
    assert page.local_button.menu() is None and page.local_button.text()=="本地切片"
    mod = recognition_folder(tmp_path, "modulation")
    emitter = recognition_folder(tmp_path, "emitter")
    choices = [(mod, mod/"16QAM"/"1.npy"), (mod, None), (emitter, emitter/"T10"/"2.npy")]
    def choose(parent, title, directory, pattern):
        folder, selection = choices.pop(0)
        assert Path(directory) == folder and "*.npy" in pattern
        return (str(selection) if selection else "", "")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", choose)
    page.local_button.click()
    assert page.index.value() == 1 and page.path == mod/"16QAM"/"1.npy"
    assert page.count.text() == "/ 2" and not page.prev.isEnabled()
    assert not seen and page.truth.text() == "—"
    page.run.click()
    assert page.result.text() == "BPSK" and page.truth.text() == "16QAM"
    assert page.local_button.text()=="本地切片" and not page.local_button.toolTip()
    assert page.truth.mapTo(page.summary,QtCore.QPoint()).x() > page.duration.mapTo(page.summary,QtCore.QPoint()).x()
    assert page.score.text() == "81.23%"
    window.switch_page(window.dashboard_index)
    window.open_inference()
    page.local_button.click()  # Cancel keeps the current inference.
    assert page.index.value() == 1 and page.truth.text() == "16QAM"
    page.task.setCurrentText("辐射源识别")
    assert page.index.value() == 1 and page.path == emitter/"T3"/"1.npy"
    assert list(page.groups) == ["T3", "T6", "T10"]
    assert page.result.text() == page.truth.text() == "—"
    page.local_button.click()
    assert page.index.value() == 2 and page.index.maximum() == 2 and not page.next.isEnabled()
    page.run.click()
    assert page.truth.text() == "T10" and page.result.text() == "T6"
    assert page.local_button.text()=="本地切片" and not page.local_button.toolTip()
    assert [k for k, _ in seen] == ["modulation", "emitter"]
    np.testing.assert_array_equal(seen[-1][1], np.load(tmp_path/"0.npy")[1])
    page.prev.click()
    assert page.truth.text() == "—" and page.path == emitter/"T10"/"1.npy"
    assert not page.prev.isEnabled()
    assert not choices
    np.save(page.path, np.zeros(1024, dtype=np.complex64))
    page.next.click()
    page.prev.click()
    assert not page.run.isEnabled() and page.data is None and page.truth.text() == "—"
    assert not window.segments.rows and not window.local_button.isChecked()


@pytest.mark.parametrize("task", ["modulation", "emitter"])
def test_per_class_probability_matches_softmax_and_clears(window, tmp_path, monkeypatch, task):
    from scipy.special import softmax
    from usrp_studio import recognition
    labels = recognition.LABELS[task]
    logits = np.array([-15., 1.8, -1.1, 3.8, .2, 3., 1.4, -3.])[:len(labels)]
    expected = softmax(logits)
    def scores(x, model):
        if model != task:
            return np.array([[8., 0., 0., 0., 0., 0.]])
        return logits[None, :]
    monkeypatch.setattr(recognition, "load_model", lambda folder, key: key)
    monkeypatch.setattr(recognition, "scores", scores)
    path = tmp_path / "iq.npy"
    np.save(path, np.exp(.013j * np.arange(2048)))
    window.open_inference(path, 1)
    page = window.inference_page
    page.task.setCurrentIndex(page.task.findData(task))
    page.run.click()
    assert any(label.text() == "概率" for label in page.summary.findChildren(QtWidgets.QLabel))
    assert any(label.text() == "各类别概率"
               for label in page.confidence_panel.findChildren(QtWidgets.QLabel))
    assert page.result.text() == labels[expected.argmax()]
    for key, prob, row in zip(labels, expected, page.rows):
        name, bar, text = row
        assert name.text() == key
        assert bar.value() == round(prob * bar.maximum())
        assert text.text() == ("<0.01%" if prob < .0001 else f"{prob:.2%}")
        for widget in row:
            assert float(widget.toolTip().split("=")[1]) == pytest.approx(prob, rel=1e-9, abs=0)
    page.next.click()
    assert all(not widget.toolTip() for row in page.rows for widget in row)


def test_task_specific_model_selection(window, tmp_path, monkeypatch):
    from usrp_studio import segment_ui
    rows = []
    for mod in ("BPSK", "64QAM"):
        np.save(tmp_path/f"{mod}.npy", np.ones(1024, dtype=np.complex64))
        rows.append(dict(split="test", mod=mod, tx="T6", file=f"{mod}.npy", count=1,
                         repeat=9, stamp="2026-10-31_08-42-23"))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(
        length=1024, rate=400000, kind="recovered", records=rows)))
    window.segments.root = tmp_path
    window.open_inference()
    page = window.inference_page
    from usrp_studio.recognition import checkpoint
    root = gui.asset("models")
    calls = []
    def predict(data, task, folder):
        calls.append((task, folder))
        return [(segment_ui.LABELS[task][0], .8)]
    monkeypatch.setattr(segment_ui, "predict", predict)
    for task, best in (("modulation", 4), ("emitter", 12)):
        page.task.setCurrentIndex(page.task.findData(task))
        default = checkpoint(root, task)
        other = checkpoint(root, "emitter" if task == "modulation" else "modulation")
        chosen = checkpoint(root, task, best)
        page.run.click()
        assert calls[-1] == (task, default)
        sample = page.data
        options = ["", str(other), str(chosen)]
        def choose(parent, title, directory, pattern):
            assert Path(directory) == default.parent and "*.npz" in pattern
            assert page.task.currentText() in title
            return options.pop(0), ""
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", choose)
        page.model_button.click()
        assert page.model_paths[task] == default and page.result.text() != "—"
        page.model_button.click()
        assert page.model_paths[task] == default and page.detail.text()
        page.model_button.click()
        assert not options and page.model_paths[task] == chosen and page.data is sample
        assert page.model_button.text() == "模型" and "轮" not in page.model_button.toolTip()
        assert page.result.text() == "—" and not len(page.signal_views.scatter.data)
        page.run.click()
        assert calls[-1] == (task, chosen)
    page.task.setCurrentIndex(0)
    for index in range(page.task.count()):
        page.task.setCurrentIndex(index)
        assert page.model_button.text() == "模型" and "轮" not in page.model_button.toolTip()
    assert page.model_paths["modulation"] == checkpoint(root, "modulation", 4)
    assert page.model_paths["emitter"] == checkpoint(root, "emitter", 12)


def test_recognition_missing_task_and_empty_directory(window, tmp_path, monkeypatch):
    window.segments.root = tmp_path
    window.open_inference()
    page = window.inference_page
    assert not page.run.isEnabled() and not page.index.isEnabled()
    np.save(tmp_path/"sample.npy", np.ones(1024, dtype=np.complex64))
    row = dict(split="test", mod="BPSK", tx="T4", file="sample.npy", count=1,
               repeat=9, stamp="2026-10-31_08-42-23")
    (tmp_path/"manifest.json").write_text(json.dumps(dict(
        length=1024, rate=400000, kind="recovered", records=[row])))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    page.local_button.click()
    assert not page.run.isEnabled() and page.count.text() == "/ 0"
    page.task.setCurrentText("辐射源识别")
    assert page.run.isEnabled() and page.index.maximum() == 1
    page.run.click()
    assert page.truth.text() == "T4"
    page.task.setCurrentText("调制识别")
    assert not page.run.isEnabled() and page.data is None and page.truth.text() == "—"
    assert not page.groups and not len(page.signal_views.scatter.data)


def test_inference_preserves_panels_on_success_and_error(app,window,tmp_path,monkeypatch):
    from usrp_studio import segment_ui
    p=tmp_path/'raw.npy'
    np.save(p,np.exp(.01j*np.arange(2048)))
    window.open_inference(p)
    page=window.inference_page
    for _ in range(5):app.processEvents()
    before=page.run.mapTo(page,QtCore.QPoint(0,0))
    widgets=(page.signal_views,page.summary,page.confidence_panel)
    assert all(w.isVisible() for w in widgets)
    page.run.click()
    for _ in range(5):app.processEvents()
    assert page.run.mapTo(page,QtCore.QPoint(0,0))==before
    assert all(w.isVisible() for w in widgets)
    def fail(*args):
        raise ValueError("模型加载失败")
    monkeypatch.setattr(segment_ui,"predict",fail)
    page.run.click()
    assert all(w.isVisible() for w in widgets)
    assert page.result.text()=='—' and page.detail.text()=='模型加载失败'
    assert page.signal_views.i_curve.getData()[1] is None
    assert page.run.isEnabled()

def test_recovered_inference_never_demodulates_again(app, window, tmp_path, monkeypatch):
    from usrp_studio import segment_ui
    def unexpected(*args, **kwargs):
        pytest.fail("Recovered data was sent to the raw receiver")
    monkeypatch.setattr(gui, "recover_constellation", unexpected)
    monkeypatch.setattr(segment_ui, "predict", lambda raw, task, folder:
                        [(name, float(i == 0)) for i, name in enumerate(segment_ui.LABELS[task])])
    p = tmp_path / "recovered.npy"
    z = np.exp(.037j * np.arange(1024)).astype(np.complex64)
    np.save(p, z)
    before = p.read_bytes()
    window.open_inference(p)
    page = window.inference_page
    views = page.signal_views
    assert views.isVisible() and not len(views.scatter.data)
    page.run.click()
    assert views.isVisible() and page.confidence_panel.isVisible()
    assert page.result.text() == "BPSK" and page.score.text() == ">99.99%"
    assert views.constellation_title.text() == "星座图" and not views.plots[1].toolTip()
    np.testing.assert_array_equal(views.scatter.data["x"], z[::16].real)
    np.testing.assert_array_equal(views.scatter.data["y"], z[::16].imag)
    assert p.read_bytes() == before
    p.with_suffix(".json").write_text(json.dumps({"source":"sample__original_real.csv"}))
    page.load(p)
    assert not page.run.isEnabled() and not len(views.scatter.data)
    assert "Recovered" in page.detail.text()

@pytest.mark.parametrize("task,labels", [
    ("调制识别", ("BPSK", "QPSK", "8PSK", "16PSK", "16QAM", "64QAM")),
    ("辐射源识别", ("T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10")),
])
def test_fixed_score_slots_and_persistent_panels(app, window, tmp_path, monkeypatch, task, labels):
    from usrp_studio import segment_ui
    path = tmp_path / "recovered.npy"
    np.save(path, np.exp(.03j*np.arange(2048)))
    window.resize(1480, 960)
    window.open_inference(path, 1)
    page = window.inference_page
    assert page.task.findText(task) >= 0
    page.task.setCurrentText(task)
    panels = (page.summary, page.signal_views, page.confidence_panel)

    def layout_state():
        for _ in range(3):
            app.processEvents()
        assert all(p.isVisible() for p in panels)
        assert tuple(n.text() for n, _, _ in page.rows if n.isVisible()) == labels
        return [p.geometry() for p in panels] + [n.geometry() for n, _, _ in page.rows if n.isVisible()]

    def predict(data, key, folder):
        if key != page.task.currentData():
            return [("BPSK", 1.)]
        winner = labels[-1] if page.index.value() == 1 else labels[1]
        return [(winner, .93), (labels[0], .07)] + [
            (k, 0.) for k in reversed(labels) if k not in (winner, labels[0])]

    monkeypatch.setattr(segment_ui, "predict", predict)
    initial = layout_state()
    for index, winner in [(1, labels[-1]), (2, labels[1])]:
        page.index.setValue(index)
        assert layout_state() == initial
        assert all(v.text() == "—" for v in (page.result, page.score, page.power, page.duration))
        assert all(bar.value() == 0 and val.text() == "—" for _, bar, val in page.rows)
        assert page.signal_views.i_curve.getData()[1] is None
        page.run.click()
        assert layout_state() == initial
        assert page.result.text() == winner and page.score.text() == "93.00%"
        for key, (_, bar, score) in zip(labels, page.rows):
            expected = 9300 if key == winner else 700 if key == labels[0] else 0
            assert bar.value() == expected
            assert score.text() == (f"{expected/100:.2f}%" if expected else "<0.01%")
    page.task.setCurrentIndex(1-page.task.currentIndex())
    assert all(v.text() == "—" for v in (page.result, page.score, page.power, page.duration))
    assert all(p.isVisible() for p in panels)


def test_export_controls_share_input_edges(app,window):
    window.switch_page(window.data_index)
    for size in ((1080,700),(1480,960),(1720,1040)):
        window.resize(*size)
        for _ in range(4):app.processEvents()
        for panel in window.exports.values():
            fields=[panel[k] for k in ('source','directory','precision','digits')]
            assert len({(w.mapTo(window,QtCore.QPoint()).x(),w.width()) for w in fields})==1


def test_export_panels_and_record_selection(app,window,tmp_path):
    window.switch_page(window.data_index)
    app.processEvents()
    page=window.pages.widget(window.data_index)
    titles=[l.text() for l in page.findChildren(QtWidgets.QLabel)]
    assert 'NPY 导出' in titles and 'CSV 导出' in titles
    assert not {'文件采样率','分段长度'} & set(titles)
    assert all(titles.count(t)==2 for t in ('源文件','导出地址','数据精度','小数位数'))
    src=tmp_path/'complex.npy'
    np.save(src,np.array([1.12345678-.8765432j,.25j]))
    event={'task':window.read_plan().tasks()[0],'folder':tmp_path,
           'metadata':{'baseband_filename':src.name,'baseband_samples':2,'mean_power_dbfs':-4,'simulated':True}}
    window._result_row(event)
    other={**event,'metadata':{**event['metadata'],'baseband_filename':'other.npy'}}
    window._result_row(other)
    from PySide6.QtTest import QTest
    table=window.result_table
    table.setCurrentCell(1,0)
    QTest.keyClick(table,QtCore.Qt.Key.Key_Up)
    assert all(panel['source'].text()==str(src) for panel in window.exports.values())
    for i,filename in [(1,'other.npy'),(0,src.name)]:
        QTest.mouseClick(table.viewport(),QtCore.Qt.MouseButton.LeftButton,
                         pos=table.visualItemRect(table.item(i,0)).center())
        assert all(panel['source'].text()==str(tmp_path/filename) for panel in window.exports.values())
    for kind,panel in window.exports.items():
        assert panel['source'].text()==str(src)
        panel['directory'].setText(str(tmp_path/kind))
        panel['precision'].setCurrentIndex(panel['precision'].findData(32))
        panel['digits'].setCurrentIndex(panel['digits'].findData(3))
        panel['action'].click()
        deadline=time.monotonic()+4
        while window.busy and time.monotonic()<deadline:
            app.processEvents();time.sleep(.01)
        assert not window.busy and '已导出 2 点' in window.data_status.text()
        notice=window.export_notice
        assert notice.isVisible() and notice.windowTitle()=='导出成功'
        assert str(tmp_path/kind/f'complex.{kind}') in notice.findChild(QtWidgets.QTextEdit).toPlainText()
        notice.accept()
        assert window.export_notice is None
    assert (tmp_path/'csv/complex.csv').read_text().splitlines()==['I,Q','1.123,-0.877','0.000,0.250']
    np.testing.assert_array_equal(np.load(tmp_path/'npy/complex.npy'),np.array([1.123-.877j,.25j],np.complex64))
    assert not window.messages


def test_export_notice_uses_actual_filename_and_reports_errors(app,window,tmp_path,monkeypatch):
    opened=[]
    monkeypatch.setattr(QtGui.QDesktopServices,'openUrl',lambda url:opened.append(Path(url.toLocalFile())) or True)
    src=tmp_path/'same.npy'
    np.save(src,np.array([1+1j],np.complex64))
    panel=window.exports['npy']
    panel['directory'].setText(str(tmp_path))
    def export(source):
        panel['source'].setText(source)
        panel['action'].click()
        deadline=time.monotonic()+4
        while window.busy and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.01)
        assert not window.busy and window.export_notice.isVisible()
        return window.export_notice
    dialog=export(str(src))
    out=tmp_path/'same_1.npy'
    assert dialog.windowTitle()=='导出成功' and out.is_file()
    assert str(out) in dialog.findChild(QtWidgets.QTextEdit).toPlainText()
    next(b for b in dialog.findChildren(QtWidgets.QPushButton) if b.text()=='打开文件夹').click()
    assert opened==[tmp_path] and window.export_notice is None
    for bad in ('',str(tmp_path/'missing.npy')):
        dialog=export(bad)
        assert dialog.windowTitle()=='导出失败' and '导出失败' in window.data_status.text()
        assert all(b.text()!='打开文件夹' for b in dialog.findChildren(QtWidgets.QPushButton))


def test_discovery_is_not_service_health_and_plan_refresh_keeps_status(app,window,monkeypatch):
    found=[]
    monkeypatch.setattr(gui,'discover_devices',lambda _:found)
    window.backend.setCurrentIndex(window.backend.findData('ni'))
    assert window.header_state.text()=='未检测'
    def check(expected):
        window.check_connection()
        deadline=time.monotonic()+3
        while window._probe_pending and time.monotonic()<deadline:
            app.processEvents();time.sleep(.01)
        assert not window._probe_pending
        assert window.header_state.text()==expected
        window.refresh_plan()
        assert window.header_state.text()==expected
        assert window.local_run_server is None
    check('未连接')
    found.append({'address':'192.168.88.88'})
    check('未连接')
    found.append({'address':window.rx_device.text()})
    check('仅接收连接')
    found.append({'address':window.tx_device.text()})
    check('已连接')
    del found[1]
    check('仅发射连接')
    window.rx_device.setText(window.tx_device.text())
    check('配置错误')
    def fail(path):raise RuntimeError('driver error')
    monkeypatch.setattr(gui,'discover_devices',fail)
    check('检测失败')
    assert 'driver error' in window.connection_status.text()


def test_probe_from_previous_settings_cannot_overwrite_new_status(app,window):
    window.backend.setCurrentIndex(window.backend.findData('ni'))
    revision=window._probe_revision
    window.rx_device.setText('192.168.11.12')
    result=dict(job='devices',revision=revision,value=('已连接','旧地址',[]))
    window.handle_job(result)
    assert window.header_state.text()=='未检测'
    window.backend.setCurrentIndex(window.backend.findData('simulation'))
    window.handle_job(result)
    assert window.header_state.text()=='仿真'


def test_centered_fields_and_tables_and_compact_y_axis(app,window):
    center=QtCore.Qt.AlignmentFlag.AlignCenter
    window.apply_button.click()
    assert window.format_choice.single_combo.currentText()=='QPSK'
    for field in [window.rate_input.single_spin,*window._numbers,window.distance_editor.rows[0]['distance'],
                  window.rx_device,window.output_dir,window.exports['csv']['directory']]:
        assert field.alignment() & center==center
    for c in range(window.task_table.columnCount()):
        assert window.task_table.item(0,c).textAlignment()==center.value
    views=window.signal_views
    views.update_data(np.exp(.1j*np.arange(1024))*.66,400000,{'modulation':None})
    for _ in range(5):app.processEvents()
    window.grab()
    left=views.plots[0].getAxis('left')
    assert left.label.x()>0
    assert len({p.getViewBox().width() for p in views.plots})==1


def test_device_actions_align_and_feedback_stays_dismissed(app,window,monkeypatch):
    window.switch_page(window.devices_index)
    page=window.pages.widget(window.devices_index).widget()
    assert not hasattr(window,'driver_status')
    left,right=window.discovery_feedback,window.connection_feedback
    assert not left.isVisible() and not right.isVisible()
    def aligned():
        for _ in range(4):app.processEvents()
        buttons=[window.find_button,window.ip_button,window.check_button]
        assert len({b.mapTo(page,b.rect().topLeft()).y() for b in buttons})==1
        assert len({b.height() for b in buttons})==1
    for mode in ('two_pc','single_pc'):
        window.topology.setCurrentIndex(window.topology.findData(mode))
        aligned()
    found=[]
    monkeypatch.setattr(gui,'discover_devices',lambda _:found)
    window.backend.setCurrentIndex(window.backend.findData('ni'))
    def settle():
        deadline=time.monotonic()+4
        while window._probe_pending and time.monotonic()<deadline:
            app.processEvents();time.sleep(.01)
        assert not window._probe_pending
        aligned()
    window._probe_devices()
    settle()
    assert not left.isVisible() and not right.isVisible()
    window.find_button.click()
    settle()
    assert left.isVisible() and not right.isVisible()
    assert left.mark.accessibleName()=='失败' and '未发现' in left.message.text()
    window.check_button.click()
    settle()
    assert right.isVisible() and right.mark.accessibleName()=='失败'
    left.dismiss.click()
    assert not left.isVisible() and right.isVisible()
    found.extend([{'address':window.tx_device.text()},{'address':window.rx_device.text()}])
    window._probe_devices()
    settle()
    assert not left.isVisible() and right.mark.accessibleName()=='成功'
    assert window.header_state.text()=='已连接'
    right.dismiss.click()
    window.find_button.click()
    settle()
    assert not right.isVisible() and left.mark.accessibleName()=='成功'
    assert window.rx_device.text() in left.message.text()
    left.dismiss.click()
    window._probe_devices()
    settle()
    assert not left.isVisible() and not right.isVisible()


def test_local_ip_result_respects_closing_and_latest_query(app,window,monkeypatch):
    window.switch_page(window.devices_index)
    left=window.discovery_feedback
    jobs=[]
    monkeypatch.setattr(window,'background',lambda kind,fn,**ctx:jobs.append(dict(job=kind,**ctx)))
    window.ip_button.click()
    assert left.isVisible() and not left.mark.isVisible()
    left.dismiss.click()
    window.handle_job(dict(jobs[0],value=['192.168.0.1']))
    assert not left.isVisible()
    window.ip_button.click()
    window.handle_job(dict(jobs[1],error='查询失败'))
    assert left.message.text()=='查询失败' and left.mark.accessibleName()=='失败'
    window.ip_button.click()
    window.handle_job(dict(jobs[2],value=['192.168.1.2']))
    window.handle_job(dict(jobs[1],value=['192.168.0.1']))
    assert left.message.text()=='192.168.1.2' and left.mark.accessibleName()=='成功'
    window.find_button.click()
    window.handle_job(dict(jobs[2],value=['192.168.2.3']))
    assert '192.168.2.3' not in left.message.text()


@pytest.mark.parametrize('task,label',[('modulation','CPFSK'),('emitter','1-11')])
def test_openset_source_truth_and_threshold_are_independent(app,window,tmp_path,monkeypatch,task,label):
    import hashlib
    from usrp_studio import segment_ui
    from usrp_studio.openset import ood_folder
    from usrp_studio.segments import recognition_folder
    z=np.exp(.03j*np.arange(2048)).astype(np.complex64).reshape(2,1024)
    np.save(tmp_path/'rec.npy',z)
    row=dict(tx='T6',mod='BPSK',split='test',count=2,repeat=9,stamp='s',file='rec.npy')
    (tmp_path/'manifest.json').write_text(json.dumps(dict(length=1024,rate=400000,kind='recovered',records=[row])))
    known='BPSK' if task=='modulation' else 'T6'
    id_dir=recognition_folder(tmp_path,task)/known
    ood=ood_folder(tmp_path,task)
    id_dir.mkdir(parents=True)
    (ood/label).mkdir(parents=True)
    rows=[]
    for i,arr in enumerate(z,1):
        np.save(id_dir/f'{i}.npy',arr)
        target=ood/label/f'{i}.npy'
        np.save(target,arr)
        rows.append(dict(label=label,number=i,frames=8,frame_length=128,
                         sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    (ood/'manifest.json').write_text(json.dumps(dict(length=1024,records=rows)))
    window.segments.root=tmp_path
    window.open_inference()
    page=window.inference_page
    page.task.setCurrentIndex(page.task.findData(task+'_open'))
    assert page.score_heading.text()=='置信度' and page.truth.text()=='—'
    assert not page.power.isVisible() and not page.duration.isVisible()
    assert [w.text() for w in page.summary.findChildren(QtWidgets.QLabel,'StatLabel')
            if w.isVisible()]==['识别结果','置信度','真实标签']
    assert page.ood_button.isVisible() and page.local_button.isVisible() and page.local_button.text()=='已知类'
    assert page.path is None and page.data is None and not page.run.isEnabled()
    assert page.histogram.id_label.text()=='已知类'
    calls=[]
    def predict(x,key,model):
        calls.append(x.copy())
        return [(known,.52 if len(calls)==1 else .91)]
    monkeypatch.setattr(segment_ui,'predict',predict)
    monkeypatch.setattr(segment_ui,'reference',lambda *args:np.linspace(.7,.95,100))
    assert not page.histogram.findChildren(QtWidgets.QPushButton)
    paths=[ood/label/'1.npy',id_dir/'2.npy',ood/label/'1.npy',id_dir/'2.npy']
    dialogs=[]
    def choose(parent,title,root,pattern):
        dialogs.append((title,Path(root)))
        return str(paths.pop(0)),''
    monkeypatch.setattr(QtWidgets.QFileDialog,'getOpenFileName',choose)
    page.ood_button.click()
    assert dialogs==[('未知类',ood)]
    assert page.path==ood/label/'1.npy' and page.index.maximum()==2
    assert page.ood_button.text()=='未知类' and not page.ood_button.toolTip()
    assert page.run.isEnabled() and page.histogram.marker is None and page.truth.text()=='—'
    page.run.click()
    assert page.truth.text()=='未知类' and page.result.text()=='未知类'
    assert page.duration.text()=='—' and len(page.signal_views.scatter.data)==1024
    assert page.score.text()=='0.520000'
    assert page.histogram.current.text()=='当前 0.520000'
    assert page.histogram.cutoff.text()=='阈值 0.712500'
    assert '归一化' not in page.score.toolTip()
    assert not any(k in page.score.toolTip() for k in ('MSP','EBO'))
    assert page.histogram.marker.value()==.52 and np.array_equal(calls[0],z[0])
    assert '已知类验证集' in page.score.toolTip() and 'ID' not in page.histogram.plot.toolTip()
    assert page.local_button.isVisible() and page.local_button.text()=='已知类'
    for w,h in ((1080,700),(1480,970)):
        window.resize(w,h)
        for _ in range(4):app.processEvents()
        assert abs(page.confidence_panel.width()-page.distribution_panel.width())<=1
    page.next.click()
    assert page.truth.text()==page.score.text()==page.result.text()=='—'
    assert page.histogram.marker is None and page.histogram.curve is None
    assert page.path==ood/label/'2.npy' and page.index.value()==2 and page.ood_button.text()=='未知类'
    page.run.click()
    assert page.truth.text()=='未知类' and page.result.text()=='已知类'
    assert page.histogram.marker.value()==.91 and page.score.text()=='0.910000'
    assert len(calls)==2 and np.array_equal(calls[1],z[1])
    page.local_button.click()
    assert dialogs[-1]==(page.task.currentText()+' · 已知类',id_dir.parent)
    assert page.path==id_dir/'2.npy' and page.run.isEnabled()
    assert page.truth.text()=='—' and page.histogram.marker is None
    page.run.click()
    assert page.truth.text()=='已知类' and page.result.text()=='已知类'
    page.prev.click()
    assert page.path==id_dir/'1.npy' and page.result.text()=='—'
    page.ood_button.click()
    assert page.path==ood/label/'1.npy' and page.truth.text()=='—'
    page.run.click()
    assert page.truth.text()=='未知类'
    other='emitter_open' if task=='modulation' else 'modulation_open'
    page.task.setCurrentIndex(page.task.findData(other))
    assert page.ood_button.isVisible() and page.local_button.isVisible() and page.local_button.text()=='已知类'
    assert page.path is None and page.data is None and not page.run.isEnabled()
    assert page.histogram.marker is None and page.truth.text()=='—'
    page.task.setCurrentIndex(page.task.findData(task))
    assert not page.distribution_panel.isVisible() and not page.ood_button.isVisible()
    assert page.score_heading.text()=='概率' and page.local_button.isVisible()
    assert page.power.isVisible() and page.duration.isVisible()
    page.local_button.click()
    assert page.path==id_dir/'2.npy' and page.run.isEnabled()
    page.run.click()
    assert page.truth.text()==known and page.duration.text()=='2.56 ms'
    assert not page.signal_views.normalized_frequency


def test_openset_validation_references_and_density():
    from usrp_studio.openset import reference
    from usrp_studio.recognition import checkpoint
    from usrp_studio.score_panel import smooth_density
    for task,epoch in [('modulation',1),('modulation',4),('emitter',1),('emitter',12)]:
        model=checkpoint(gui.asset('models'),task,epoch)
        r=reference(model,task,gui.asset('ood'))
        threshold=np.quantile(r,.05)
        report=json.loads((gui.asset('ood')/f'{task}_{epoch}.json').read_bytes())
        assert len(r)==report['counts']['val'] and np.all((r>=0)&(r<=1))
        assert threshold==pytest.approx(report['MSP']['threshold'],abs=1e-12)
        assert np.mean(r>=threshold)==pytest.approx(.95,abs=1/len(r))
        grid,density=smooth_density(r)
        assert np.all(np.isfinite(density)) and np.all(density>=0)
        assert np.sum(density)*(grid[1]-grid[0])==pytest.approx(1.)

def test_openset_raw_score_boundary(window):
    page=window.inference_page
    r=np.linspace(.7,.95,101)
    threshold=np.quantile(r,.05)
    for score,expected in [(np.nextafter(threshold,0),'未知类'),(threshold,'已知类'),
                           (.99999999,'已知类'),(1.,'已知类')]:
        page._update_decision('BPSK',score,r)
        assert page.result.text()==expected and page.histogram.marker.value()==score
        assert page.histogram.cutoff.text()=='阈值 0.712500'
        assert page.score.text()==('>0.999999' if .999999<score<1 else f'{score:.6f}')
