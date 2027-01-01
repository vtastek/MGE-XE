namespace MGEgui.DistantLand {
    partial class DistantLandForm {
        /// <summary>
        /// Required designer variable.
        /// </summary>
        private System.ComponentModel.IContainer components = null;

        /// <summary>
        /// Clean up any resources being used.
        /// </summary>
        /// <param name="disposing">true if managed resources should be disposed; otherwise, false.</param>
        protected override void Dispose(bool disposing) {
            if (disposing && (components != null)) {
                components.Dispose();
            }
            base.Dispose(disposing);
        }

        #region Windows Form Designer generated code

        /// <summary>
        /// Required method for Designer support - do not modify
        /// the contents of this method with the code editor.
        /// </summary>
        private void InitializeComponent() {
            this.components = new System.ComponentModel.Container();
            System.ComponentModel.ComponentResourceManager resources = new System.ComponentModel.ComponentResourceManager(typeof(DistantLandForm));
            this.backgroundWorker = new System.ComponentModel.BackgroundWorker();
            this.statusBar = new System.Windows.Forms.StatusStrip();
            this.statusProgress = new System.Windows.Forms.ToolStripProgressBar();
            this.statusWarnings = new System.Windows.Forms.ToolStripSplitButton();
            this.statusText = new System.Windows.Forms.ToolStripStatusLabel();
            this.DudMenu = new System.Windows.Forms.ContextMenuStrip(this.components);
            this.tabControl = new System.Windows.Forms.TabControl();
            this.tabPlugs = new System.Windows.Forms.TabPage();
            this.tableLayoutPlugins = new System.Windows.Forms.TableLayoutPanel();
            this.clbPlugsModList = new MGEgui.DistantLand.BetterCheckedListBox();
            this.lInstructions = new System.Windows.Forms.Label();
            this.lPlugsModList = new System.Windows.Forms.Label();
            this.bPlugsFromINI = new System.Windows.Forms.Button();
            this.bPlugsAll = new System.Windows.Forms.Button();
            this.bPlugsClear = new System.Windows.Forms.Button();
            this.bPlugsDirs = new System.Windows.Forms.Button();
            this.gbPlugsSort = new System.Windows.Forms.GroupBox();
            this.rbPlugsName = new System.Windows.Forms.RadioButton();
            this.rbPlugsType = new System.Windows.Forms.RadioButton();
            this.rbPlugsLoad = new System.Windows.Forms.RadioButton();
            this.bPlugsRun = new System.Windows.Forms.Button();
            this.cmbStatSkipMipLevels = new System.Windows.Forms.ComboBox();
            this.lStatSkipMipLevels = new System.Windows.Forms.Label();
            this.tabFinish = new System.Windows.Forms.TabPage();
            this.lFinishDesc = new System.Windows.Forms.Label();
            this.bFinish = new System.Windows.Forms.Button();
            this.bStatReport = new System.Windows.Forms.Button();
            this.toolTip = new System.Windows.Forms.ToolTip(this.components);
            this.statusBar.SuspendLayout();
            this.tabControl.SuspendLayout();
            this.tabPlugs.SuspendLayout();
            this.tableLayoutPlugins.SuspendLayout();
            this.gbPlugsSort.SuspendLayout();
            this.tabFinish.SuspendLayout();
            this.SuspendLayout();
            // 
            // backgroundWorker
            // 
            this.backgroundWorker.ProgressChanged += new System.ComponentModel.ProgressChangedEventHandler(this.UpdateProgress);
            // 
            // statusBar
            // 
            this.statusBar.Items.AddRange(new System.Windows.Forms.ToolStripItem[] {
                                    this.statusProgress,
                                    this.statusWarnings,
                                    this.statusText});
            this.statusBar.Location = new System.Drawing.Point(0, 399);
            this.statusBar.Name = "statusBar";
            this.statusBar.Size = new System.Drawing.Size(594, 22);
            this.statusBar.TabIndex = 0;
            this.statusBar.Text = "statusStrip1";
            // 
            // statusProgress
            // 
            this.statusProgress.Name = "statusProgress";
            this.statusProgress.Size = new System.Drawing.Size(100, 16);
            // 
            // statusWarnings
            // 
            this.statusWarnings.Enabled = false;
            this.statusWarnings.ForeColor = System.Drawing.Color.Red;
            this.statusWarnings.Image = ((System.Drawing.Image)(resources.GetObject("statusWarnings.Image")));
            this.statusWarnings.ImageTransparentColor = System.Drawing.Color.Transparent;
            this.statusWarnings.Name = "statusWarnings";
            this.statusWarnings.Size = new System.Drawing.Size(89, 20);
            this.statusWarnings.Text = "Warnings";
            this.statusWarnings.ToolTipText = "View warnings from last setup step";
            this.statusWarnings.ButtonClick += new System.EventHandler(this.statusWarnings_ButtonClick);
            // 
            // statusText
            // 
            this.statusText.Name = "statusText";
            this.statusText.Size = new System.Drawing.Size(0, 17);
            // 
            // DudMenu
            // 
            this.DudMenu.Name = "DudMenu";
            this.DudMenu.Size = new System.Drawing.Size(61, 4);
            // 
            // tabControl
            // 
            this.tabControl.Appearance = System.Windows.Forms.TabAppearance.FlatButtons;
            this.tabControl.ItemSize = new System.Drawing.Size(0, 1);
            this.tabControl.SizeMode = System.Windows.Forms.TabSizeMode.Fixed;
            this.tabControl.Controls.Add(this.tabPlugs);
            this.tabControl.Controls.Add(this.tabFinish);
            this.tabControl.Dock = System.Windows.Forms.DockStyle.Fill;
            this.tabControl.Location = new System.Drawing.Point(0, 0);
            this.tabControl.Name = "tabControl";
            this.tabControl.SelectedIndex = 0;
            this.tabControl.Size = new System.Drawing.Size(594, 399);
            this.tabControl.TabIndex = 1;
            this.tabControl.Selecting += new System.Windows.Forms.TabControlCancelEventHandler(this.tabControl_Selecting);
            // 
            // tabPlugs
            // 
            this.tabPlugs.Controls.Add(this.tableLayoutPlugins);
            this.tabPlugs.Controls.Add(this.lPlugsModList);
            this.tabPlugs.Controls.Add(this.bPlugsFromINI);
            this.tabPlugs.Controls.Add(this.bPlugsAll);
            this.tabPlugs.Controls.Add(this.bPlugsClear);
            this.tabPlugs.Controls.Add(this.bPlugsDirs);
            this.tabPlugs.Controls.Add(this.gbPlugsSort);
            this.tabPlugs.Controls.Add(this.bPlugsRun);
            this.tabPlugs.Controls.Add(this.lStatSkipMipLevels);
            this.tabPlugs.Controls.Add(this.cmbStatSkipMipLevels);
            this.tabPlugs.Location = new System.Drawing.Point(4, 27);
            this.tabPlugs.Name = "tabPlugs";
            this.tabPlugs.Padding = new System.Windows.Forms.Padding(3);
            this.tabPlugs.Size = new System.Drawing.Size(586, 368);
            this.tabPlugs.TabIndex = 0;
            this.tabPlugs.Text = "Plugins";
            this.tabPlugs.UseVisualStyleBackColor = true;
            // 
            // tableLayoutPlugins
            // 
            this.tableLayoutPlugins.Anchor = ((System.Windows.Forms.AnchorStyles)((((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Bottom) 
                                    | System.Windows.Forms.AnchorStyles.Left) 
                                    | System.Windows.Forms.AnchorStyles.Right)));
            this.tableLayoutPlugins.ColumnCount = 1;
            this.tableLayoutPlugins.ColumnStyles.Add(new System.Windows.Forms.ColumnStyle(System.Windows.Forms.SizeType.Percent, 100F));
            this.tableLayoutPlugins.Controls.Add(this.clbPlugsModList, 0, 0);
            this.tableLayoutPlugins.Controls.Add(this.lInstructions, 0, 1);
            this.tableLayoutPlugins.Location = new System.Drawing.Point(6, 25);
            this.tableLayoutPlugins.Name = "tableLayoutPlugins";
            this.tableLayoutPlugins.RowCount = 2;
            this.tableLayoutPlugins.RowStyles.Add(new System.Windows.Forms.RowStyle(System.Windows.Forms.SizeType.Percent, 100F));
            this.tableLayoutPlugins.RowStyles.Add(new System.Windows.Forms.RowStyle());
            this.tableLayoutPlugins.Size = new System.Drawing.Size(418, 344);
            this.tableLayoutPlugins.TabIndex = 8;
            // 
            // clbPlugsModList
            // 
            this.clbPlugsModList.Anchor = ((System.Windows.Forms.AnchorStyles)((((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Bottom) 
                                    | System.Windows.Forms.AnchorStyles.Left) 
                                    | System.Windows.Forms.AnchorStyles.Right)));
            this.clbPlugsModList.CheckOnClick = true;
            this.clbPlugsModList.ContextMenuStrip = this.DudMenu;
            this.clbPlugsModList.FormattingEnabled = true;
            this.clbPlugsModList.IntegralHeight = false;
            this.clbPlugsModList.Location = new System.Drawing.Point(0, 0);
            this.clbPlugsModList.Margin = new System.Windows.Forms.Padding(0);
            this.clbPlugsModList.Name = "clbPlugsModList";
            this.clbPlugsModList.Size = new System.Drawing.Size(418, 323);
            this.clbPlugsModList.TabIndex = 0;
            this.clbPlugsModList.ItemCheck += new System.Windows.Forms.ItemCheckEventHandler(this.clbPlugsModList_ItemCheck);
            // 
            // lInstructions
            // 
            this.lInstructions.AutoSize = true;
            this.lInstructions.Location = new System.Drawing.Point(3, 326);
            this.lInstructions.Margin = new System.Windows.Forms.Padding(3);
            this.lInstructions.MaximumSize = new System.Drawing.Size(380, 0);
            this.lInstructions.Name = "lInstructions";
            this.lInstructions.Size = new System.Drawing.Size(339, 15);
            this.lInstructions.TabIndex = 7;
            this.lInstructions.Text = "Besides the mods of the game, tick your grass mods.";
            // 
            // lPlugsModList
            // 
            this.lPlugsModList.AutoSize = true;
            this.lPlugsModList.Location = new System.Drawing.Point(3, 5);
            this.lPlugsModList.Name = "lPlugsModList";
            this.lPlugsModList.Size = new System.Drawing.Size(225, 15);
            this.lPlugsModList.TabIndex = 0;
            this.lPlugsModList.Text = "Mods to take into the distant land";
            // 
            // bPlugsFromINI
            // 
            this.bPlugsFromINI.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.bPlugsFromINI.Location = new System.Drawing.Point(430, 25);
            this.bPlugsFromINI.Name = "bPlugsFromINI";
            this.bPlugsFromINI.Size = new System.Drawing.Size(148, 25);
            this.bPlugsFromINI.TabIndex = 1;
            this.bPlugsFromINI.Text = "As in the game";
            this.bPlugsFromINI.UseVisualStyleBackColor = true;
            this.bPlugsFromINI.Click += new System.EventHandler(this.bPlugsFromINI_Click);
            // 
            // bPlugsAll
            // 
            this.bPlugsAll.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.bPlugsAll.Location = new System.Drawing.Point(430, 56);
            this.bPlugsAll.Name = "bPlugsAll";
            this.bPlugsAll.Size = new System.Drawing.Size(148, 25);
            this.bPlugsAll.TabIndex = 2;
            this.bPlugsAll.Text = "Select all";
            this.bPlugsAll.UseVisualStyleBackColor = true;
            this.bPlugsAll.Click += new System.EventHandler(this.bPlugsAll_Click);
            // 
            // bPlugsClear
            // 
            this.bPlugsClear.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.bPlugsClear.Location = new System.Drawing.Point(430, 87);
            this.bPlugsClear.Name = "bPlugsClear";
            this.bPlugsClear.Size = new System.Drawing.Size(148, 23);
            this.bPlugsClear.TabIndex = 3;
            this.bPlugsClear.Text = "Clear selected";
            this.bPlugsClear.UseVisualStyleBackColor = true;
            this.bPlugsClear.Click += new System.EventHandler(this.bPlugsClear_Click);
            // 
            // bPlugsDirs
            // 
            this.bPlugsDirs.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.bPlugsDirs.Location = new System.Drawing.Point(430, 118);
            this.bPlugsDirs.Name = "bPlugsDirs";
            this.bPlugsDirs.Size = new System.Drawing.Size(148, 25);
            this.bPlugsDirs.TabIndex = 4;
            this.bPlugsDirs.Text = "Plugin directories...";
            this.bPlugsDirs.UseVisualStyleBackColor = true;
            this.bPlugsDirs.Click += new System.EventHandler(this.bPlugsDirs_Click);
            // 
            // gbPlugsSort
            // 
            this.gbPlugsSort.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.gbPlugsSort.Controls.Add(this.rbPlugsName);
            this.gbPlugsSort.Controls.Add(this.rbPlugsType);
            this.gbPlugsSort.Controls.Add(this.rbPlugsLoad);
            this.gbPlugsSort.Location = new System.Drawing.Point(430, 155);
            this.gbPlugsSort.Name = "gbPlugsSort";
            this.gbPlugsSort.Size = new System.Drawing.Size(148, 94);
            this.gbPlugsSort.TabIndex = 5;
            this.gbPlugsSort.TabStop = false;
            this.gbPlugsSort.Text = "Sort view:";
            // 
            // rbPlugsName
            // 
            this.rbPlugsName.AutoSize = true;
            this.rbPlugsName.Location = new System.Drawing.Point(6, 19);
            this.rbPlugsName.Name = "rbPlugsName";
            this.rbPlugsName.Size = new System.Drawing.Size(71, 19);
            this.rbPlugsName.TabIndex = 0;
            this.rbPlugsName.Text = "by name";
            this.rbPlugsName.UseVisualStyleBackColor = true;
            this.rbPlugsName.CheckedChanged += new System.EventHandler(this.pluginsSort);
            // 
            // rbPlugsType
            // 
            this.rbPlugsType.AutoSize = true;
            this.rbPlugsType.Location = new System.Drawing.Point(6, 42);
            this.rbPlugsType.Name = "rbPlugsType";
            this.rbPlugsType.Size = new System.Drawing.Size(64, 19);
            this.rbPlugsType.TabIndex = 1;
            this.rbPlugsType.TabStop = true;
            this.rbPlugsType.Text = "by type";
            this.rbPlugsType.UseVisualStyleBackColor = true;
            this.rbPlugsType.CheckedChanged += new System.EventHandler(this.pluginsSort);
            // 
            // rbPlugsLoad
            // 
            this.rbPlugsLoad.AutoSize = true;
            this.rbPlugsLoad.Location = new System.Drawing.Point(6, 65);
            this.rbPlugsLoad.Name = "rbPlugsLoad";
            this.rbPlugsLoad.Size = new System.Drawing.Size(95, 19);
            this.rbPlugsLoad.TabIndex = 2;
            this.rbPlugsLoad.Text = "by load order";
            this.rbPlugsLoad.UseVisualStyleBackColor = true;
            this.rbPlugsLoad.CheckedChanged += new System.EventHandler(this.pluginsSort);
            // 
            // bPlugsRun
            // 
            this.bPlugsRun.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Bottom | System.Windows.Forms.AnchorStyles.Right)));
            this.bPlugsRun.Enabled = false;
            this.bPlugsRun.Location = new System.Drawing.Point(430, 342);
            this.bPlugsRun.Name = "bPlugsRun";
            this.bPlugsRun.Size = new System.Drawing.Size(148, 25);
            this.bPlugsRun.TabIndex = 7;
            this.bPlugsRun.Text = "Make distant land";
            this.bPlugsRun.UseVisualStyleBackColor = true;
            this.bPlugsRun.Click += new System.EventHandler(this.bPlugsRun_Click);
            // 
            // cmbStatSkipMipLevels
            // 
            this.cmbStatSkipMipLevels.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.cmbStatSkipMipLevels.DropDownStyle = System.Windows.Forms.ComboBoxStyle.DropDownList;
            this.cmbStatSkipMipLevels.Items.AddRange(new object[] {
                                    "Full size",
                                    "Half (recommended)",
                                    "Quarter",
                                    "Eighth"});
            this.cmbStatSkipMipLevels.Location = new System.Drawing.Point(430, 281);
            this.cmbStatSkipMipLevels.Name = "cmbStatSkipMipLevels";
            this.cmbStatSkipMipLevels.Size = new System.Drawing.Size(148, 23);
            this.cmbStatSkipMipLevels.TabIndex = 6;
            // 
            // lStatSkipMipLevels
            // 
            this.lStatSkipMipLevels.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.lStatSkipMipLevels.Location = new System.Drawing.Point(427, 260);
            this.lStatSkipMipLevels.Name = "lStatSkipMipLevels";
            this.lStatSkipMipLevels.Size = new System.Drawing.Size(154, 18);
            this.lStatSkipMipLevels.Text = "Distant textures (mipmap)";
            // 
            // tabFinish
            // 
            this.tabFinish.Controls.Add(this.lFinishDesc);
            this.tabFinish.Controls.Add(this.bFinish);
            this.tabFinish.Controls.Add(this.bStatReport);
            this.tabFinish.Location = new System.Drawing.Point(4, 27);
            this.tabFinish.Name = "tabFinish";
            this.tabFinish.Size = new System.Drawing.Size(586, 368);
            this.tabFinish.TabIndex = 4;
            this.tabFinish.Text = "Finished";
            this.tabFinish.UseVisualStyleBackColor = true;
            // 
            // lFinishDesc
            // 
            this.lFinishDesc.AutoSize = true;
            this.lFinishDesc.Location = new System.Drawing.Point(11, 8);
            this.lFinishDesc.Name = "lFinishDesc";
            this.lFinishDesc.Size = new System.Drawing.Size(229, 15);
            this.lFinishDesc.TabIndex = 0;
            this.lFinishDesc.Text = "Waiting for statics generation to complete";
            // 
            // bFinish
            // 
            this.bFinish.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.bFinish.Enabled = false;
            this.bFinish.Location = new System.Drawing.Point(430, 310);
            this.bFinish.Name = "bFinish";
            this.bFinish.Size = new System.Drawing.Size(148, 25);
            this.bFinish.TabIndex = 1;
            this.bFinish.Text = "Finish";
            this.bFinish.UseVisualStyleBackColor = true;
            this.bFinish.Click += new System.EventHandler(this.bFinish_Click);
            //
            // bStatReport
            //
            this.bStatReport.Anchor = ((System.Windows.Forms.AnchorStyles)((System.Windows.Forms.AnchorStyles.Top | System.Windows.Forms.AnchorStyles.Right)));
            this.bStatReport.Enabled = false;
            this.bStatReport.Location = new System.Drawing.Point(276, 310);
            this.bStatReport.Name = "bStatReport";
            this.bStatReport.Size = new System.Drawing.Size(148, 25);
            this.bStatReport.TabIndex = 2;
            this.bStatReport.Text = "View report";
            this.bStatReport.UseVisualStyleBackColor = true;
            this.bStatReport.Click += new System.EventHandler(this.bStatReport_Click);
            // 
            // DistantLandForm
            // 
            this.AutoScaleDimensions = new System.Drawing.SizeF(96F, 96F);
            this.AutoScaleMode = System.Windows.Forms.AutoScaleMode.Dpi;
            this.ClientSize = new System.Drawing.Size(594, 421);
            this.Controls.Add(this.tabControl);
            this.Controls.Add(this.statusBar);
            this.Font = new System.Drawing.Font("Segoe UI", 9F, System.Drawing.FontStyle.Regular, System.Drawing.GraphicsUnit.Point, ((byte)(0)));
            this.Icon = global::MGEgui.Properties.Resources.AppIcon;
            this.MinimumSize = new System.Drawing.Size(610, 460);
            this.Name = "DistantLandForm";
            this.StartPosition = System.Windows.Forms.FormStartPosition.CenterParent;
            this.Text = "Distant land";
            this.FormClosing += new System.Windows.Forms.FormClosingEventHandler(this.DistantLandForm_FormClosing);
            this.statusBar.ResumeLayout(false);
            this.statusBar.PerformLayout();
            this.tabControl.ResumeLayout(false);
            this.tabPlugs.ResumeLayout(false);
            this.tabPlugs.PerformLayout();
            this.tableLayoutPlugins.ResumeLayout(false);
            this.tableLayoutPlugins.PerformLayout();
            this.gbPlugsSort.ResumeLayout(false);
            this.gbPlugsSort.PerformLayout();
            this.tabFinish.ResumeLayout(false);
            this.tabFinish.PerformLayout();
            this.ResumeLayout(false);
            this.PerformLayout();

        }
        private System.Windows.Forms.TableLayoutPanel tableLayoutPlugins;
        public System.Windows.Forms.ToolTip toolTip;
        private System.Windows.Forms.Label lInstructions;

        #endregion

        private System.ComponentModel.BackgroundWorker backgroundWorker;
        private System.Windows.Forms.StatusStrip statusBar;
        private System.Windows.Forms.ToolStripProgressBar statusProgress;
        private System.Windows.Forms.ToolStripSplitButton statusWarnings;
        private System.Windows.Forms.ToolStripStatusLabel statusText;
        private System.Windows.Forms.ContextMenuStrip DudMenu;
        private System.Windows.Forms.TabControl tabControl;
        private System.Windows.Forms.TabPage tabPlugs;
        private System.Windows.Forms.TabPage tabFinish;
        private System.Windows.Forms.Label lPlugsModList;
        private MGEgui.DistantLand.BetterCheckedListBox clbPlugsModList;
        private System.Windows.Forms.Button bPlugsFromINI;
        private System.Windows.Forms.Button bPlugsAll;
        private System.Windows.Forms.Button bPlugsClear;
        private System.Windows.Forms.Button bPlugsDirs;
        private System.Windows.Forms.GroupBox gbPlugsSort;
        private System.Windows.Forms.RadioButton rbPlugsName;
        private System.Windows.Forms.RadioButton rbPlugsType;
        private System.Windows.Forms.RadioButton rbPlugsLoad;
        private System.Windows.Forms.Button bPlugsRun;
        private System.Windows.Forms.ComboBox cmbStatSkipMipLevels;
        private System.Windows.Forms.Label lStatSkipMipLevels;
        private System.Windows.Forms.Label lFinishDesc;
        private System.Windows.Forms.Button bFinish;
        private System.Windows.Forms.Button bStatReport;
    }
}